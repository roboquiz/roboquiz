"""Bounded, evidence-only MiniMax context; no summary model or private archive.

The physical episode, tool de-duplication and stop guards are owned by the policy
and never reset here. Only complete, acknowledged conversation transactions are
retired; recent assistant messages, including reasoning, are kept verbatim.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
from pathlib import Path

from .io import write_json


CONTEXT_REVISION = 'minimax-context-compaction-v2'
CONTEXT_CONFIG = dict(transaction_trigger=32, nonimage_trigger_bytes=128*1024,
    provider_prompt_token_trigger=128000, nonimage_hard_bytes=256*1024,
    retained_transactions=8, retained_image_batches=3, images_per_batch=3,
    summary_method='deterministic_public_state', extra_model_requests=0,
    private_reasoning_archive=False)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def checksum(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_record(path):
    path = Path(path)
    if not path.is_file(): return None
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(65536), b''): digest.update(part)
    return dict(path=str(path), sha256=digest.hexdigest())


def nonimage_bytes(value):
    """Count exact JSON bytes except base64 pixels, never claim tokenizer counts."""
    def projected(item):
        if isinstance(item, dict):
            return {key: (entry.split(',', 1)[0]+',[pixels omitted for local accounting]'
                          if key=='url' and isinstance(entry,str) and entry.startswith('data:image/')
                          else projected(entry)) for key, entry in item.items()}
        if isinstance(item,list): return [projected(entry) for entry in item]
        return item
    return len(encoded(projected(value)))


class ContextBudgetExceeded(RuntimeError):
    def __init__(self, public_evidence):
        super().__init__('Latest complete transaction and fixed context exceed the local context budget')
        self.public_evidence = public_evidence


class CompactVisualHistory:
    """Independent last-three carriers; retired pixel containers are released."""
    def __init__(self, audit_dir):
        self.batches = collections.deque(maxlen=CONTEXT_CONFIG['retained_image_batches'])
        self.total_batches = self.total_images = 0
        self.audit_dir = audit_dir
        self.archive = audit_dir/'visual-provenance.jsonl'
        self._message_ids = set()

    def append(self, messages, attachments, references):
        if len(attachments)!=len(references):
            raise ValueError('Every compact visual image needs exact provenance')
        for start in range(0,len(attachments),CONTEXT_CONFIG['images_per_batch']):
            images=attachments[start:start+CONTEXT_CONFIG['images_per_batch']]
            refs=references[start:start+CONTEXT_CONFIG['images_per_batch']]
            for image,reference in zip(images,refs):
                url=image['image_url']['url']
                if (not url.startswith('data:image/') or
                    hashlib.sha256(url.encode()).hexdigest()!=reference.get('data_url_sha256')):
                    raise ValueError('Compact image bytes differ from registered provenance')
            batch_id=self.total_batches
            record=dict(batch_id=batch_id,references=copy.deepcopy(refs))
            # Exact source metadata, not an assertion that this tool just ran.
            message=dict(role='user',content=[dict(type='text',text=(
                'Retained original observations from this same episode. This carrier is '
                'independent of the recent text window; source steps/tools/paths are exact: '+
                encoded(record).decode())), *images])
            self._message_ids.add(id(message))
            messages.append(message)
            if len(self.batches)==self.batches.maxlen:
                retired=self.batches[0]
                self._message_ids.discard(id(retired['message']))
                # The retired carrier can still occur in the current unclosed
                # transaction. Remove it explicitly, without touching tool results.
                messages[:]=[item for item in messages if item is not retired['message']]
            self.batches.append(dict(**record,message=message))
            with self.archive.open('ab') as stream: stream.write(encoded(record)+b'\n')
            self.total_batches+=1; self.total_images+=len(images)

    def is_carrier(self,message):
        return id(message) in self._message_ids

    def validate(self,messages):
        for message in messages:
            content=message.get('content')
            if (isinstance(content,list) and
                any(isinstance(item,dict) and item.get('type')=='image_url' for item in content) and
                not self.is_carrier(message)):
                raise ValueError('Unregistered image cannot bypass compact provenance')
        for batch in self.batches:
            images=[item for item in batch['message']['content'] if item.get('type')=='image_url']
            if len(images)!=len(batch['references']): raise ValueError('Compact carrier changed')
            for image,reference in zip(images,batch['references']):
                if hashlib.sha256(image['image_url']['url'].encode()).hexdigest()!=reference['data_url_sha256']:
                    raise ValueError('Registered compact image bytes were changed')

    def carriers(self):
        return [item['message'] for item in self.batches]

    def audit(self,message_count=None):
        batches=[dict(batch_id=item['batch_id'],references=copy.deepcopy(item['references']))
                 for item in self.batches]
        if message_count is not None:
            for index,batch in enumerate(batches):
                batch['message_index']=message_count-len(batches)+index
        count=sum(len(item['references']) for item in self.batches)
        return dict(revision=CONTEXT_REVISION,batch_limit=3,max_images_per_batch=3,
            total_batches=self.total_batches,retained_batches=batches,
            retained_image_count=count,retired_image_count=self.total_images-count,
            retired_batches_count=self.total_batches-len(batches),
            provenance_archive=file_record(self.archive),original_image_bytes_preserved=True,
            independent_image_carriers=True)


class ContextWindow:
    def __init__(self,policy):
        self.policy=policy
        self.audit_dir=Path(policy.audit)/'context_compaction'
        self.audit_dir.mkdir()
        self.visual=CompactVisualHistory(self.audit_dir)
        policy.visual_history=self.visual
        self.prefix=None
        self.groups=[]
        self.closed=0
        self.since_compaction=0
        self.compactions=0
        self.initial_task_context=None
        self.initial_instruction=None
        self.archive=self.audit_dir/'transactions.jsonl'
        self.last_state=None

    @staticmethod
    def _group_valid(group):
        assistant=group[0]
        if assistant.get('role')!='assistant': raise ValueError('Transaction must begin with assistant')
        calls=assistant.get('tool_calls') or []
        if not isinstance(calls,list): raise ValueError('Tool calls must be a list')
        expected=[call.get('id') for call in calls if isinstance(call,dict)]
        actual=[message.get('tool_call_id') for message in group[1:] if message.get('role')=='tool']
        if (len(expected)!=len(calls) or any(not isinstance(value,str) or not value for value in expected)
            or len(set(expected))!=len(expected) or actual!=expected):
            raise ValueError('Only complete, ordered assistant/tool transactions can be compacted')
        if any(message.get('role')=='assistant' for message in group[1:]):
            raise ValueError('Multiple assistant starts in a transaction')

    def _capture_initial(self,rollout):
        packet=getattr(rollout,'observation_packet',None) or {}
        if self.initial_instruction is None and isinstance(packet.get('instruction'),str):
            self.initial_instruction=packet['instruction']
        if self.initial_task_context is None and isinstance(packet.get('task_context'),dict):
            self.initial_task_context=copy.deepcopy(packet['task_context'])

    def close_transaction(self,rollout):
        """Register only newly closed groups; never reset policy/physics state."""
        self.visual.validate(self.policy.messages)
        self._capture_initial(rollout)
        text=[item for item in self.policy.messages if not self.visual.is_carrier(item)]
        # Existing groups are kept by object identity. This avoids duplicating
        # a preceding transaction when its visual carrier was independently moved.
        known={id(item) for group in self.groups for item in group['messages']}
        if self.prefix is not None: known.update(id(item) for item in self.prefix)
        new=[item for item in text if id(item) not in known]
        if self.prefix is None:
            first=next((i for i,item in enumerate(new) if item.get('role')=='assistant'),len(new))
            prefix=new[:first]
            if any(item.get('role')=='tool' for item in prefix): raise ValueError('Orphan tool prefix')
            new=new[first:]
        else: prefix=self.prefix
        starts=[i for i,item in enumerate(new) if item.get('role')=='assistant']
        if new and (not starts or starts[0]!=0): raise ValueError('Unclosed transaction tail')
        pending=[new[a:b] for a,b in zip(starts,starts[1:]+[len(new)])]
        for group in pending: self._group_valid(group)
        # All validation precedes a change or retirement of private memory.
        self.prefix=prefix
        for messages in pending:
            index=self.closed
            record=dict(transaction_id=index,message_count=len(messages),
                assistant_sha256=checksum(messages[0]),
                tool_call_id_sha256=[checksum(item['id']) for item in messages[0].get('tool_calls') or []],
                native_step_id=getattr(rollout,'tick',None),
                phase=getattr(rollout,'phase',None),model_request_count=self.policy.model_calls,
                private_reasoning_archived=False)
            with self.archive.open('ab') as stream: stream.write(encoded(record)+b'\n')
            self.groups.append(dict(transaction_id=index,messages=messages))
            self.closed+=1; self.since_compaction+=1
        self.policy.messages=self.prefix+[m for group in self.groups for m in group['messages']]

    def _state(self,rollout):
        self._capture_initial(rollout)
        packet=getattr(rollout,'observation_packet',None) or {}
        request=getattr(rollout,'request',None) or {}
        guard=self.policy.early_stop
        fields=('instruction','remaining_steps','max_episode_steps','current_state','current_eef',
                'robot_profile','observation_path','arrays_path','history_path','request_path')
        state={key:copy.deepcopy(packet[key]) for key in fields if key in packet}
        state.update(schema=CONTEXT_REVISION,task=getattr(rollout,'task',None),
            episode_id=getattr(rollout,'episode',None),native_step_id=getattr(rollout,'tick',None),
            phase=getattr(rollout,'phase',None),request_id=request.get('request_id'),
            initial_instruction=self.initial_instruction,initial_task_context=self.initial_task_context,
            next_call=copy.deepcopy(rollout.next_call()) if rollout is not None else None,
            counters=copy.deepcopy(getattr(rollout,'counters',{})),
            cumulative_model_requests=self.policy.model_calls,cumulative_tool_calls=self.policy.call_index,
            cumulative_input_rejections=self.policy.errors,
            cumulative_token_usage=copy.deepcopy(self.policy.token_usage),
            early_stop_state=dict(consecutive_action_rejections=guard.rejections,
                requests_without_native_progress=guard.idle_requests,last_tick=guard.last_tick,
                stationary_window_frames=len(guard.frames)),
            action_service_success_is_not_grasp_or_task_success=True,
            full_public_history=file_record(Path(self.policy.output)/'history.json'),
            current_observation=file_record(getattr(rollout,'observation_path','')),
            public_transaction_archive=file_record(self.archive),
            image_provenance_archive=file_record(self.visual.archive),
            public_model_tool_audit_path=str(self.policy.audit),
            audit_access='operator only; existing agent evidence allowlist unchanged')
        if getattr(guard, 'categorized_rejections', False):
            state['action_interface_revision'] = 'host-action-interface-v3'
            state['rejection_statistics'] = copy.deepcopy(guard.statistics())
        actions=[]
        for record in getattr(rollout,'history',[])[-8:]:
            item={key:record[key] for key in ('decision','start_tick','end_tick','executed_steps')
                  if type(record.get(key)) is int}
            if record.get('source')=='gpt_eef': item['source']='gpt_eef'
            if record.get('source_detail')=='eef': item['source_detail']='eef'
            response=record.get('response') or {}
            # Commanded targets are public action evidence, not object state.
            command={}
            if response.get('mode')=='eef': command['mode']='eef'
            if type(response.get('steps')) is int and 1<=response['steps']<=5:
                command['steps']=response['steps']
            targets=response.get('target') or {}
            target={}
            if isinstance(targets,dict):
                for arm in ('left','right'):
                    raw=targets.get(arm)
                    if not isinstance(raw,dict): continue
                    entry={}
                    for key,length in (('position',3),('quaternion_wxyz',4)):
                        value=raw.get(key)
                        if (isinstance(value,list) and len(value)==length and
                            all(type(n) in (int,float) and math.isfinite(n) for n in value)):
                            entry[key]=list(value)
                    if type(raw.get('gripper_closed')) is bool:
                        entry['gripper_closed']=raw['gripper_closed']
                    if entry: target[arm]=entry
            if target: command['target']=target
            item['command']=command
            actions.append(item)
        state['recent_public_actions']=actions
        return state

    def _messages(self,state):
        prefix=self.prefix if self.prefix is not None else [
            item for item in self.policy.messages if not self.visual.is_carrier(item)]
        messages=prefix+[dict(role='user',content=(
            'Host-generated public state card for this same physical episode. Recent complete '
            'tool transactions follow; earlier transactions are retired from model context. '
            'No simulator reset or action replay occurred. Command success and gripper CLOSED '
            'do not prove object grasp or task success. Current request_id/next_call are authoritative. '+
            encoded(state).decode()))]
        messages += [item for group in self.groups for item in group['messages']]
        # detail metadata is projected only; original pixel carriers/provenance
        # are untouched. Include it before exact nonimage budget accounting.
        carriers=copy.deepcopy(self.visual.carriers())
        for message in carriers:
            for item in message['content']:
                if item.get('type')=='image_url': item['image_url']['detail']='high'
        messages += carriers
        return messages

    def _count(self,messages):
        payload=dict(getattr(self.policy,'context_payload_metadata',{}),
                     messages=messages,tools=self.policy.specs)
        return nonimage_bytes(payload)

    def project(self,rollout):
        self.visual.validate(self.policy.messages)
        known={id(item) for group in self.groups for item in group['messages']}
        if self.prefix is None:
            if any(item.get('role') not in ('system','user') for item in self.policy.messages
                   if not self.visual.is_carrier(item)):
                raise ValueError('Complete the tool transaction before projecting context')
        else:
            known.update(id(item) for item in self.prefix)
            if any(id(item) not in known for item in self.policy.messages if not self.visual.is_carrier(item)):
                raise ValueError('Complete the new transaction before projecting context')
        state=self._state(rollout)
        messages=self._messages(state)
        before=self._count(messages)
        reasons=[]
        if self.since_compaction>=CONTEXT_CONFIG['transaction_trigger']: reasons.append('closed_transactions')
        if before>=CONTEXT_CONFIG['nonimage_trigger_bytes']: reasons.append('nonimage_soft_budget')
        if getattr(self.policy,'last_prompt_tokens',0)>=CONTEXT_CONFIG['provider_prompt_token_trigger']:
            reasons.append('provider_prompt_tokens')
        if len(self.groups)>CONTEXT_CONFIG['retained_transactions']: reasons.append('transaction_window')
        retired=[]
        while len(self.groups)>CONTEXT_CONFIG['retained_transactions']:
            retired.append(self.groups.pop(0)['transaction_id'])
        messages=self._messages(state)
        size=self._count(messages)
        # A soft trigger prepares a conservative window; only a hard budget
        # permits retiring additional complete groups, keeping the newest exact.
        while size>CONTEXT_CONFIG['nonimage_hard_bytes'] and len(self.groups)>1:
            retired.append(self.groups.pop(0)['transaction_id'])
            messages=self._messages(state)
            size=self._count(messages)
        visual=self.visual.audit(len(messages))
        retained=[item['transaction_id'] for item in self.groups]
        audit=dict(revision=CONTEXT_REVISION,config=CONTEXT_CONFIG,
            local_nonimage_bytes=size,local_nonimage_byte_limit=CONTEXT_CONFIG['nonimage_hard_bytes'],
            nonimage_accounting='exact UTF-8 JSON except image data-url pixels; not a tokenizer',
            total_closed_transactions=self.closed,retained_transactions=retained,
            retained_transaction_count=len(retained),retired_transaction_count=self.closed-len(retained),
            public_state=state,visual_history=visual,
            private_reasoning_handling='retained assistant unchanged; retired private memory released; SHA only',
            extra_summary_requests=0,physical_episode_reset=False,physical_action_replay=False)
        if size>CONTEXT_CONFIG['nonimage_hard_bytes']:
            evidence=dict(revision=CONTEXT_REVISION,category='context_budget',
                local_nonimage_bytes=size,local_nonimage_byte_limit=CONTEXT_CONFIG['nonimage_hard_bytes'],
                model_request_index=self.policy.model_calls,retained_transactions=retained,
                fixed_and_latest_transaction_must_remain_complete=True,http_request_sent=False)
            write_json(self.audit_dir/'context-budget-exceeded.json',evidence)
            raise ContextBudgetExceeded(evidence)
        # This is the only live textual history from this point. Retired private
        # fields lose all component/policy references rather than being archived.
        if self.prefix is not None:
            self.policy.messages=self.prefix+[m for group in self.groups for m in group['messages']]
        if reasons or retired:
            self.compactions+=1
            record=dict(audit,compaction_index=self.compactions,trigger_reasons=reasons,
                nonimage_bytes_before=before,nonimage_bytes_after=size,
                retired_this_compaction=retired,transactions_since_previous_compaction=self.since_compaction)
            write_json(self.audit_dir/f'compaction_{self.compactions:05d}.json',record)
            self.since_compaction=0
        audit['compaction_count']=self.compactions
        self.last_state=state
        return messages,audit
