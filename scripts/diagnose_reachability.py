#!/usr/bin/env python3
"""
Diagnostic tool to understand why strawberry positions are unreachable.
This helps debug coordinate transformations and workspace limits.
"""

import numpy as np

# From your logs - the detected world positions that failed
unreachable_positions = [
    [-0.123458, -0.061773, 1.022393],
    [-0.019510, -0.046694, 1.065296],
    [0.116644, -0.064800, 1.062532]
]

# From detection logs - the camera frame position
camera_position = [-0.018892, -0.047711, 0.38207]

print("=" * 70)
print("🔍 STRAWBERRY REACHABILITY DIAGNOSTIC")
print("=" * 70)

print("\n📍 Camera position in world frame:")
print(f"   X={camera_position[0]:.3f}, Y={camera_position[1]:.3f}, Z={camera_position[2]:.3f}")

print("\n🍓 Detected strawberry positions (WORLD FRAME):")
for i, pos in enumerate(unreachable_positions, 1):
    distance_from_camera = np.linalg.norm(np.array(pos) - np.array(camera_position))
    print(f"\n   Strawberry {i}:")
    print(f"      Position: X={pos[0]:.3f}, Y={pos[1]:.3f}, Z={pos[2]:.3f}")
    print(f"      Distance from camera: {distance_from_camera:.3f} m")
    print(f"      Height above ground: {pos[2]:.3f} m")

print("\n" + "=" * 70)
print("⚠️  POTENTIAL ISSUES DETECTED:")
print("=" * 70)

# Check Z height
avg_z = np.mean([pos[2] for pos in unreachable_positions])
print(f"\n1. HEIGHT ISSUE:")
print(f"   Average strawberry height: {avg_z:.3f} m (~{avg_z*100:.0f} cm)")
print(f"   Camera height: {camera_position[2]:.3f} m (~{camera_position[2]*100:.0f} cm)")
if avg_z > 0.8:
    print(f"   ❌ Strawberries at {avg_z:.2f}m seem TOO HIGH!")
    print(f"      → Expected: 0.3-0.6m (typical table/plant height)")
    print(f"      → Check TF from camera_optical_frame to world")

# Check XY spread
x_coords = [pos[0] for pos in unreachable_positions]
y_coords = [pos[1] for pos in unreachable_positions]
x_range = max(x_coords) - min(x_coords)
y_range = max(y_coords) - min(y_coords)

print(f"\n2. WORKSPACE SPREAD:")
print(f"   X range: {min(x_coords):.3f} to {max(x_coords):.3f} (span: {x_range:.3f}m)")
print(f"   Y range: {min(y_coords):.3f} to {max(y_coords):.3f} (span: {y_range:.3f}m)")

# Typical Z1 arm reach
print(f"\n3. Z1 ARM WORKSPACE:")
print(f"   Typical reach: 0.4 - 0.7m radius from base")
print(f"   Typical height range: 0.0 - 0.6m (depending on base height)")
print(f"   Base is usually at ~0.0m (world origin)")

for i, pos in enumerate(unreachable_positions, 1):
    xy_dist = np.sqrt(pos[0]**2 + pos[1]**2)
    print(f"\n   Strawberry {i}:")
    print(f"      XY distance from base: {xy_dist:.3f}m")
    print(f"      Z height: {pos[2]:.3f}m")
    
    if xy_dist > 0.7:
        print(f"      ⚠️  TOO FAR horizontally (>{0.7}m)")
    if pos[2] > 0.6:
        print(f"      ⚠️  TOO HIGH (>{0.6}m)")
    if pos[2] < 0.0:
        print(f"      ⚠️  BELOW GROUND (<0.0m)")

print("\n" + "=" * 70)
print("💡 RECOMMENDED ACTIONS:")
print("=" * 70)

print("""
1. CHECK TF TREE:
   ros2 run tf2_tools view_frames
   → Look at transform from 'camera_color_optical_frame' to 'world'
   → Verify camera height is reasonable (should be ~0.3-0.5m)

2. CHECK STATIC TRANSFORMS:
   ros2 run tf2_ros tf2_echo world camera_color_optical_frame
   → Translation Z should be camera height above ground
   → If Z is wrong, fix in your launch file or TF publisher

3. VERIFY CAMERA CALIBRATION:
   - Check camera intrinsics (focal length, principal point)
   - Verify depth scaling factor
   - Camera might be mounted upside-down or rotated

4. TEST WITH KNOWN OBJECT:
   - Place object at known position (measure with ruler)
   - Compare detected position vs actual position
   - This reveals systematic errors

5. ADJUST WORKSPACE LIMITS:
   If positions are correct but still "unreachable":
   - Check IK solver workspace limits in arm control config
   - May need to adjust joint limits or collision checks
""")

print("=" * 70)
