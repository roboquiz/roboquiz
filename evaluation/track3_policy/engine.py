"""Pure state machine. Times are simulation seconds; no task/stage semantics."""
import math
from collections import deque


def finite_vector(value, size):
    return (isinstance(value, (list, tuple)) and len(value) == size
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in value))


def quaternion(pose):
    if not finite_vector(pose, 7):
        return None
    q = pose[3:]
    n = math.sqrt(sum(x*x for x in q))
    return [x/n for x in q] if n > 1e-12 else None


def rotation_angle(a, b):
    return math.degrees(2*math.acos(min(1., abs(sum(x*y for x, y in zip(a, b))))))


def tilt_angle(q, axis):
    w, x, y, z = q
    n = math.sqrt(sum(a*a for a in axis))
    rz = (2*(x*z-w*y)*axis[0] + 2*(y*z+w*x)*axis[1]
          + (1-2*(x*x+y*y))*axis[2]) / n
    return math.degrees(math.acos(max(-1., min(1., rz))))


def forces(pair):
    if not pair or pair.get('status') != 'available':
        return None
    norms = pair.get('finger_force_norms_n')
    vectors = pair.get('finger_shape_force_vectors_n')
    if not finite_vector(norms, 2) or min(norms) < 0 or not isinstance(vectors, list) or len(vectors) != 2:
        return None
    sums = []
    for shapes in vectors:
        if not shapes or not all(finite_vector(v, 3) for v in shapes):
            return None
        sums.append([sum(v[k] for v in shapes) for k in range(3)])
    return norms, sums


def contact_evidence(pair, config):
    """Normalize physical-force and garment-geometry contact evidence."""
    force_pair = forces(pair)
    if force_pair is not None:
        norms, vectors = force_pair
        lengths = [math.sqrt(sum(x*x for x in v)) for v in vectors]
        opposed = (min(lengths) > 1e-12 and
                   sum(a*b for a, b in zip(*vectors))/(lengths[0]*lengths[1])
                   <= math.cos(math.radians(config['grasp_opposition_deg']))+1e-9)
        return dict(kind='rigid_contact_force',
                    grasp=min(norms) >= config['contact_enter_n'] and opposed,
                    lost=max(norms) <= config['contact_exit_n'])

    if not pair or pair.get('status') != 'available_geometric':
        return None
    if pair.get('evidence_type') != 'garment_surface_distance':
        return None
    distances = pair.get('finger_surface_distances_m')
    if not finite_vector(distances, 2) or min(distances) < 0:
        return None
    return dict(kind='garment_surface_geometry',
                grasp=max(distances) <= config['garment_contact_enter_m'],
                lost=min(distances) >= config['garment_contact_exit_m'])


class ArmTracker:
    def __init__(self, config, arm, emit):
        self.c, self.arm, self.emit = config, arm, emit
        self.last_t = None
        self.history = deque()
        self.timers = {}
        self.cycle = None
        self.hold = None
        self.next_operation = 0
        self.invalid_state = False
        self.pushes = {}

    def event(self, action, event, t, **data):
        self.emit(dict(kind='action', arm=self.arm, action=action, event=event,
                       confirmed_time_s=t, **data))

    def quality(self, reason, t, **data):
        self.emit(dict(kind='quality', arm=self.arm, reason=reason, sim_time_s=t, **data))

    def dwell(self, key, condition, duration, t):
        if not condition:
            self.timers.pop(key, None)
            return False
        start = self.timers.setdefault(key, t)
        return t-start >= duration-1e-9

    def end_hold(self, t, reason):
        if not self.hold:
            return
        for action in ('rotate', 'tip'):
            if self.hold.get(action):
                self.event(action, 'end', t, object=self.hold['object'],
                           operation_id=self.hold['id'], reason=reason)
        self.hold = None
        self.timers.clear()

    def end_cycle(self, t, complete):
        cycle = self.cycle
        if cycle and not cycle['established']:
            if complete and cycle['valid'] and cycle['qualified']:
                self.event('grasp_invalid', 'occurred', t, onset_time_s=cycle['start'],
                           reason='closed_cycle_without_established_grasp')
            else:
                self.quality('grasp_undetermined', t, cycle_start_s=cycle['start'])
        self.cycle = None
        self.history.clear()
        self.timers.pop('closed', None)

    def interrupt(self, t, reason):
        if self.hold:
            self.quality('tracking_lost', t, object=self.hold['object'], reason_detail=reason)
        self.end_hold(t, reason)
        self.end_cycle(t, False)
        self.timers.clear()
        self.history.clear()
        self.pushes.clear()

    def finish(self, t, complete=True):
        self.pushes.clear()
        self.end_cycle(t, complete)
        if self.hold:
            self.quality('still_holding' if complete else 'interrupted', t,
                         object=self.hold['object'], operation_id=self.hold['id'])
        self.end_hold(t, 'episode_end' if complete else 'interrupted')

    def sample(self, t, opening, contacts, objects):
        if self.last_t is not None:
            if t <= self.last_t:
                return
            if t-self.last_t > self.c['max_sample_gap_s']+1e-9:
                self.interrupt(t, 'observation_gap')
                self.quality('observation_gap', t)
        self.last_t = t
        if not isinstance(opening, (float, int)) or not math.isfinite(opening):
            if not self.invalid_state:
                self.interrupt(t, 'invalid_gripper')
                self.quality('invalid_gripper', t)
            self.invalid_state = True
            return
        if self.invalid_state:
            self.quality('gripper_recovered', t)
            self.invalid_state = False
        self.detect_push(t, contacts, objects)
        pairs = {o: contact_evidence(p, self.c) for o, p in contacts.items()}
        complete = bool(pairs) and all(p is not None for p in pairs.values())

        if self.cycle and opening-self.cycle['min'] >= self.c['closure_delta']-1e-9:
            self.end_cycle(t, complete)
        self.history.append((t, opening, complete))
        while self.history and t-self.history[0][0] > self.c['closure_window_s']+1e-9:
            self.history.popleft()
        if not self.cycle:
            peak_t, peak, _ = max(self.history, key=lambda x: x[1])
            if peak-opening >= self.c['closure_delta']-1e-9:
                self.cycle = dict(start=peak_t, min=opening,
                                  valid=all(v for ht, _, v in self.history if ht >= peak_t),
                                  established=self.hold is not None, qualified=False)
        if self.cycle:
            self.cycle['min'] = min(self.cycle['min'], opening)
            self.cycle['valid'] &= complete
            if self.dwell('closed', opening <= self.c['grasp_closed_max'],
                          self.c['invalid_closed_dwell_s'], t):
                self.cycle['qualified'] = True

        if self.hold:
            h = self.hold
            pair = pairs.get(h['object'])
            if pair is None:
                self.interrupt(t, 'contact_unavailable')
                return
            h['min_open'] = min(h['min_open'], opening)
            lost = pair['lost']
            if lost:
                h['opening_evidence'] |= opening-h['min_open'] > self.c['opening_delta']
            else:
                h['opening_evidence'] = False
            if self.dwell('loss', lost, self.c['loss_dwell_s'], t):
                action = 'release' if h['opening_evidence'] else 'drop'
                self.event(action, 'occurred', t, object=h['object'], operation_id=h['id'],
                           onset_time_s=self.timers['loss'])
                self.end_hold(t, action)
                return
            self.held_pose(t, objects.get(h['object'], {}).get('pose'))
            return

        candidates = []
        for obj, pair in pairs.items():
            if pair is None:
                continue
            if pair['grasp'] and opening <= self.c['grasp_closed_max']:
                candidates.append((obj, pair['kind']))
        # Multiple simultaneously qualifying objects have no unique grasp identity.
        selected = candidates[0] if len(candidates) == 1 else None
        obj = selected[0] if selected else None
        for key in list(self.timers):
            if key.startswith('grasp:') and key != 'grasp:'+str(obj):
                self.timers.pop(key)
        if obj is not None and self.dwell('grasp:'+obj, True, self.c['grasp_dwell_s'], t):
            onset = self.timers['grasp:'+obj]
            self.next_operation += 1
            self.hold = dict(id=self.next_operation, object=obj, min_open=opening,
                             evidence_type=selected[1],
                             opening_evidence=False, q0=quaternion(objects.get(obj, {}).get('pose')),
                             rotate=False, rotate_done=False, tip=False)
            if self.cycle:
                self.cycle['established'] = True
            self.event('grasp', 'occurred', t, object=obj, operation_id=self.next_operation,
                       onset_time_s=onset, evidence_type=selected[1])
            self.timers.clear()
            self.held_pose(t, objects.get(obj, {}).get('pose'))

    def detect_push(self, t, contacts, objects):
        """Report sustained force-backed object translation without a grasp."""
        for obj in list(self.pushes):
            if obj not in contacts or (self.hold and self.hold['object'] == obj):
                del self.pushes[obj]
        for obj, pair in contacts.items():
            if self.hold and self.hold['object'] == obj:
                self.pushes.pop(obj, None)
                continue
            norms = pair.get('finger_force_norms_n') if isinstance(pair, dict) and pair.get('status') == 'available' else None
            pose = objects.get(obj, {}).get('pose')
            if (not finite_vector(norms, 2) or max(norms) < self.c['push_contact_n']
                    or not finite_vector(pose, 7)):
                self.pushes.pop(obj, None)
                continue
            position = pose[:3]
            state = self.pushes.get(obj)
            if state is None:
                self.pushes[obj] = dict(last_t=t, last_pos=position, onset=None,
                                        start_pos=None, emitted=False)
                continue
            dt = t - state['last_t']
            distance = math.dist(position, state['last_pos'])
            if dt <= 0 or dt > self.c['max_sample_gap_s'] + 1e-9 or distance < self.c['push_step_m']:
                state.update(last_t=t, last_pos=position, onset=None,
                             start_pos=None, emitted=False)
                continue
            if state['onset'] is None:
                state['onset'] = state['last_t']
                state['start_pos'] = state['last_pos']
            state['last_t'] = t
            state['last_pos'] = position
            displacement = math.dist(position, state['start_pos'])
            if (not state['emitted'] and t - state['onset'] >= self.c['push_dwell_s'] - 1e-9
                    and displacement >= self.c['push_displacement_m']):
                self.event('push', 'occurred', t, object=obj,
                           onset_time_s=state['onset'], contact_duration_s=t-state['onset'],
                           displacement_m=displacement, evidence_type='rigid_contact_force')
                state['emitted'] = True

    def held_pose(self, t, pose):
        h = self.hold
        q = quaternion(pose)
        if q is None:
            for action in ('rotate', 'tip'):
                if h[action]:
                    self.event(action, 'end', t, object=h['object'], operation_id=h['id'],
                               reason='pose_unavailable')
                    h[action] = False
            for key in ('rotate', 'tip_on', 'tip_off'):
                self.timers.pop(key, None)
            return
        if h['q0'] is not None and not h['rotate_done']:
            angle = rotation_angle(h['q0'], q)
            if self.dwell('rotate', angle >= self.c['rotate_deg'], self.c['rotate_dwell_s'], t):
                h['rotate'] = h['rotate_done'] = True
                self.event('rotate', 'start', t, object=h['object'], operation_id=h['id'],
                           onset_time_s=self.timers['rotate'], angle_deg=angle)
        tilt = tilt_angle(q, self.c['tip_local_axis'])
        if not h['tip']:
            if self.dwell('tip_on', tilt >= self.c['tip_enter_deg'], self.c['tip_enter_dwell_s'], t):
                h['tip'] = True
                self.timers.pop('tip_off', None)
                self.event('tip', 'start', t, object=h['object'], operation_id=h['id'],
                           onset_time_s=self.timers['tip_on'], tilt_deg=tilt)
        elif self.dwell('tip_off', tilt <= self.c['tip_exit_deg'], self.c['tip_exit_dwell_s'], t):
            h['tip'] = False
            self.timers.pop('tip_on', None)
            self.event('tip', 'end', t, object=h['object'], operation_id=h['id'], reason='upright_recovered')
