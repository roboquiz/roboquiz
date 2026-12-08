"""Read-only legacy result references. Never replace indomain with clean."""
from ..artifacts import load, checked

def verify_legacy(spec):
    report={}
    for key,record in spec["legacy"].items():
        obj=load(record)
        rows=obj.get("rows",[]) if isinstance(obj,dict) else obj
        checked_count=0
        for row in rows:
            for p,h in (("rgb","rgb_sha256"),("times","times_sha256"),("feature","feature_sha256"),
                        ("reconstruction","reconstruction_sha256"),("path","sha256"),("mask_path","mask_sha256")):
                if p in row and h in row:
                    checked({"path":row[p],"sha256":row[h]});checked_count+=1
        report[key]={"manifest":record,"artifact_checks":checked_count}
    for record in spec["stack_bowls_baseline"].values(): checked(record)
    return report
