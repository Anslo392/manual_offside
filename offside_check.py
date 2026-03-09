#!/usr/bin/env python3
import argparse
import os
import sys

import cv2
import numpy as np

#
# Constants


PITCH_W_M = 105.0          # FIFA pitch length in metres
PITCH_H_M = 68.0           # FIFA pitch width in metres
SCALE = 10                 # pixels per metre in the FIFA canvas
CANVAS_W = int(PITCH_W_M * SCALE)   # 1050
CANVAS_H = int(PITCH_H_M * SCALE)   # 680

# FIFA world coordinates (x along pitch length 0->105 m, y across width 0->68 m).
# Attacking end is at x=88.5..105, defending end at x=0..16.5, halfway at x=52.5.
FIFA_COORDS = {
    # Attacking penalty area
    "penalty_TL":   (88.5,  13.84),
    "penalty_TR":   (88.5,  54.16),
    "penalty_BL":   (105.0, 13.84),
    "penalty_BR":   (105.0, 54.16),
    # Attacking 6-yard box (goal area)
    "goal_TL":      (99.5,  24.84),
    "goal_TR":      (99.5,  43.16),
    "goal_BL":      (105.0, 24.84),
    "goal_BR":      (105.0, 43.16),
    # Attacking penalty spot (11 m from goal line)
    "pen_spot":     (94.0,  34.0),
    # Halfway line
    "halfway_L":    (52.5,   0.0),
    "halfway_R":    (52.5,  68.0),
    "center":       (52.5,  34.0),
    # Center circle extremes (radius 9.15 m)
    "circle_top":   (52.5,  24.85),
    "circle_bot":   (52.5,  43.15),
    # Defending penalty area
    "def_pen_TL":   (16.5,  13.84),
    "def_pen_TR":   (16.5,  54.16),
    "def_pen_BL":   ( 0.0,  13.84),
    "def_pen_BR":   ( 0.0,  54.16),
    # Defending 6-yard box
    "def_goal_TL":  ( 5.5,  24.84),
    "def_goal_TR":  ( 5.5,  43.16),
    "def_goal_BL":  ( 0.0,  24.84),
    "def_goal_BR":  ( 0.0,  43.16),
    # Defending penalty spot
    "def_pen_spot": (11.0,  34.0),
}

N = 4   # number of landmark points required

# BGR colours
C_CLICK  = (0,   0,   255)   # red    -- click markers
C_SLIDER = (0,   255, 255)   # yellow -- unlocked offside line
C_LOCKED = (0,   200,  50)   # green  -- locked offside line
C_WHITE  = (255, 255, 255)
C_BLACK  = (0,   0,   0)


# State


def ask_landmark_order():
    """Print all landmarks and prompt the user to pick 4 by number."""
    names = list(FIFA_COORDS.keys())
    print("\nAvailable landmarks:")
    for i, name in enumerate(names, 1):
        x, y = FIFA_COORDS[name]
        print(f"  {i:2d}. {name:<16} ({x:5.1f}, {y:5.2f})")
    while True:
        raw = input('\nPick 4 landmarks (e.g. "1 2 11 12"): ').strip()
        try:
            indices = [int(t) for t in raw.split()]
        except ValueError:
            print("  Enter 4 integers separated by spaces.")
            continue
        if len(indices) != 4:
            print("  Need exactly 4 numbers.")
            continue
        if len(set(indices)) != 4:
            print("  All 4 must be different.")
            continue
        if any(i < 1 or i > len(names) for i in indices):
            print(f"  Numbers must be 1\u2013{len(names)}.")
            continue
        selected = [names[i - 1] for i in indices]
        print(f"  Selected: {selected}\n")
        return selected


def init_state(broadcast, ref_img, landmark_order):
    return {
        "phase":          "PICKING",   # "PICKING" | "SLIDER"
        "broadcast":      broadcast,
        "ref_img":        ref_img,
        "landmark_order": landmark_order,
        "src_clicks":     [],          # pixel pts clicked on broadcast
        "dst_clicks":     [],          # pixel pts clicked on reference image (sub-mode A)
        "H":              None,
        "warped":         None,
        "out_w":          CANVAS_W,
        "out_h":          CANVAS_H,
        "slider_x":       CANVAS_W // 2,
        "locked":         False,
        "line_thickness": 2,
    }


# Rendering


def _banner(img, lines, alpha=0.60):
    """Overlay a semi-transparent dark banner with text at the top-left."""
    out = img.copy()
    if not lines:
        return out
    sizes = [cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0] for l in lines]
    bw = max(s[0] for s in sizes) + 20
    bh = len(lines) * 25 + 12
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (bw, bh), C_BLACK, -1)
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (8, 20 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1, cv2.LINE_AA)
    return out


def _draw_clicks(img, clicks, color=C_CLICK):
    out = img.copy()
    for idx, (x, y) in enumerate(clicks):
        cv2.circle(out, (x, y), 7, color, -1)
        cv2.putText(out, str(idx + 1), (x + 9, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def _vline(img, x, locked, thickness=2):
    out   = img.copy()
    color = C_LOCKED if locked else C_SLIDER
    cv2.line(out, (x, 0), (x, out.shape[0] - 1), color, thickness, cv2.LINE_AA)
    label = f"x={x}px" + ("  [LOCKED]" if locked else "  [click to lock]")
    cv2.putText(out, label, (max(0, x - 55), 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return out


def _backproject_line(x, H_inv, out_h):
    """Back-project a vertical line at canvas column x into broadcast pixel space."""
    pts  = np.float32([[[x, 0]], [[x, out_h - 1]]])
    back = cv2.perspectiveTransform(pts, H_inv)
    p1   = (int(back[0, 0, 0]), int(back[0, 0, 1]))
    p2   = (int(back[1, 0, 0]), int(back[1, 0, 1]))
    return p1, p2


def render(state):
    phase     = state["phase"]
    broadcast = state["broadcast"]
    ref_img   = state["ref_img"]
    src       = state["src_clicks"]
    dst       = state["dst_clicks"]

    if phase == "PICKING":
        names  = state["landmark_order"]
        blines = ["Click 4 landmarks on broadcast image:"]
        for i, name in enumerate(names):
            if i < len(src):
                marker = "v"
            elif i == len(src):
                marker = ">"
            else:
                marker = " "
            blines.append(f"  {i+1}. {name}  {marker}")
        blines += ["", "R=reset  Q=quit"]
        bvis = _banner(broadcast, blines)
        bvis = _draw_clicks(bvis, src)
        cv2.imshow("Broadcast", bvis)

        if ref_img is not None:
            rlines = [
                "Click matching landmarks on reference pitch:",
                f"  ({len(dst)}/{N} done)",
                "",
                "R=reset  Q=quit",
            ]
            rvis = _banner(ref_img, rlines)
            rvis = _draw_clicks(rvis, dst)
            cv2.imshow("Reference Pitch", rvis)

    elif phase == "SLIDER":
        H      = state["H"]
        warped = state["warped"]
        x      = state["slider_x"]
        locked = state["locked"]

        thickness = state["line_thickness"]
        wvis   = _vline(warped, x, locked, thickness)
        wlines = ["Offside line  |  R=reset  S=save  Space=lock  Q=quit"]
        wvis   = _banner(wvis, wlines)
        cv2.imshow("Top-Down View", wvis)

        H_inv  = np.linalg.inv(H)
        p1, p2 = _backproject_line(x, H_inv, state["out_h"])
        bvis   = broadcast.copy()
        color  = C_LOCKED if locked else C_SLIDER
        cv2.line(bvis, p1, p2, color, thickness, cv2.LINE_AA)
        blines = ["Back-projected offside line  |  R=reset  S=save  Q=quit"]
        bvis   = _banner(bvis, blines)
        cv2.imshow("Broadcast", bvis)


# Homography computation & warp


def _compute_H(src_pts, dst_pts):
    H, _ = cv2.findHomography(np.float32(src_pts), np.float32(dst_pts), cv2.RANSAC)
    return H


def _apply_warp(state, H, out_w, out_h):
    state["H"]        = H
    state["warped"]   = cv2.warpPerspective(state["broadcast"], H, (out_w, out_h))
    state["out_w"]    = out_w
    state["out_h"]    = out_h
    state["slider_x"] = out_w // 2
    state["phase"]    = "SLIDER"
    cv2.namedWindow("Top-Down View")


def try_commit_points(state):
    """If we have enough landmark clicks, compute H and warp."""
    src = state["src_clicks"]
    dst = state["dst_clicks"]
    ref = state["ref_img"]

    if ref is not None:
        if len(src) < N or len(dst) < N:
            return
        H = _compute_H(src, dst)
        if H is None:
            print("[error] Homography failed (points may be collinear). Resetting.")
            state["src_clicks"] = []
            state["dst_clicks"] = []
            return
        rh, rw = ref.shape[:2]
        print("[homography] Computed from reference image points.")
        _apply_warp(state, H, rw, rh)
    else:
        if len(src) < N:
            return
        dst_pts = [
            (FIFA_COORDS[n][0] * SCALE, FIFA_COORDS[n][1] * SCALE)
            for n in state["landmark_order"]
        ]
        H = _compute_H(src, dst_pts)
        if H is None:
            print("[error] Homography failed (points may be collinear). Resetting.")
            state["src_clicks"] = []
            return
        print("[homography] Computed from FIFA landmark coordinates.")
        _apply_warp(state, H, CANVAS_W, CANVAS_H)


# Mouse callbacks


def broadcast_cb(event, x, y, flags, param):
    state = param
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if state["phase"] == "PICKING" and len(state["src_clicks"]) < N:
        state["src_clicks"].append((x, y))
        print(f"  src {len(state['src_clicks'])}: ({x}, {y})")
        try_commit_points(state)
        render(state)


def ref_cb(event, x, y, flags, param):
    state = param
    if event != cv2.EVENT_LBUTTONDOWN or state["ref_img"] is None:
        return
    if state["phase"] == "PICKING" and len(state["dst_clicks"]) < N:
        state["dst_clicks"].append((x, y))
        print(f"  dst {len(state['dst_clicks'])}: ({x}, {y})")
        try_commit_points(state)
        render(state)


def slider_cb(event, x, y, flags, param):
    state = param
    if state["phase"] != "SLIDER":
        return
    if event == cv2.EVENT_MOUSEMOVE and not state["locked"]:
        state["slider_x"] = max(0, min(x, state["out_w"] - 1))
        render(state)
    elif event == cv2.EVENT_LBUTTONDOWN:
        state["locked"] = not state["locked"]
        render(state)


# Reset & save

def reset(state):
    state["phase"]      = "PICKING"
    state["src_clicks"] = []
    state["dst_clicks"] = []
    state["H"]          = None
    state["warped"]     = None
    state["locked"]     = False
    try:
        cv2.destroyWindow("Top-Down View")
    except cv2.error:
        pass
    print("[reset] Landmark selection restarted.")


def save_outputs(state, input_path):
    if state["phase"] != "SLIDER":
        print("[save] Nothing to save -- complete landmark selection first.")
        return
    base = os.path.splitext(input_path)[0]

    thickness = state["line_thickness"]
    wvis = _vline(state["warped"], state["slider_x"], state["locked"], thickness)
    cv2.imwrite(base + "_topdown.png", wvis)
    print(f"[save] Top-down:    {base}_topdown.png")

    H_inv  = np.linalg.inv(state["H"])
    p1, p2 = _backproject_line(state["slider_x"], H_inv, state["out_h"])
    ann    = state["broadcast"].copy()
    cv2.line(ann, p1, p2, C_LOCKED if state["locked"] else C_SLIDER, thickness, cv2.LINE_AA)
    cv2.imwrite(base + "_annotated.png", ann)
    print(f"[save] Annotated:   {base}_annotated.png")

#main

def main():
    parser = argparse.ArgumentParser(description="Offside line checker via homography")
    parser.add_argument("image", help="Broadcast soccer image path")
    parser.add_argument("--ref", default=None,
                        help="2D pitch reference image (enables sub-mode A)")
    args = parser.parse_args()

    broadcast = cv2.imread(args.image)
    if broadcast is None:
        sys.exit(f"[error] Could not load: {args.image}")

    ref_img = None
    if args.ref:
        ref_img = cv2.imread(args.ref)
        if ref_img is None:
            print(f"[warning] Could not load reference image: {args.ref} "
                  "-- using FIFA mode instead.")

    if ref_img is None:
        landmark_order = ask_landmark_order()
    else:
        landmark_order = []   # unused in sub-mode A

    state = init_state(broadcast, ref_img, landmark_order)

    # Set up windows
    cv2.namedWindow("Broadcast")
    cv2.createTrackbar("Line Thickness", "Broadcast", 2, 10,
                       lambda v: (state.update({"line_thickness": max(1, v)}) or
                                  render(state) if state["phase"] == "SLIDER" else None))
    cv2.setMouseCallback("Broadcast", broadcast_cb, state)

    if ref_img is not None:
        cv2.namedWindow("Reference Pitch")
        cv2.setMouseCallback("Reference Pitch", ref_cb, state)

    if state["phase"] == "SLIDER":
        cv2.setMouseCallback("Top-Down View", slider_cb, state)

    render(state)

    # Event loop
    slider_registered = (state["phase"] == "SLIDER")

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key in (ord('q'), 27):
            break

        elif key == ord('r'):
            reset(state)
            slider_registered = False
            cv2.setMouseCallback("Broadcast", broadcast_cb, state)
            if ref_img is not None:
                cv2.setMouseCallback("Reference Pitch", ref_cb, state)
            render(state)

        elif key == ord('s'):
            save_outputs(state, args.image)

        elif key == ord(' ') and state["phase"] == "SLIDER":
            state["locked"] = not state["locked"]
            render(state)

        # Register the slider callback the first time we enter SLIDER phase
        if state["phase"] == "SLIDER" and not slider_registered:
            try:
                cv2.setMouseCallback("Top-Down View", slider_cb, state)
                slider_registered = True
            except cv2.error:
                pass

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
