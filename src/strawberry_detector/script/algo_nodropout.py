# algo_nodropout.py
import numpy as np
from .grasp_utils import filter_front_and_jaw

def select_best_grasp_nodropout(npz_path, front_axis, dot_thresh=0.7):
    """Filter by approach + jaw intersection, pick top scoring grasp."""
    data = np.load(npz_path, allow_pickle=True)
    pc_full = data["pc_full"]
    pred_grasps_cam = data["pred_grasps_cam"].item()
    scores = data["scores"].item()

    fG, fS = filter_front_and_jaw(pc_full, pred_grasps_cam, scores,
                                  front_axis=front_axis, dot_thresh=dot_thresh)
    if fG is None:
        return {"ok": False, "reason": "no_grasp_after_filter"}

    sc = fS[-1]
    idx = int(np.argmax(sc))
    best = fG[-1][idx]
    return {
        "ok": True,
        "best_grasp": best,
        "best_score": float(sc[idx]),
        "n_survivors": int(len(sc))
    }
