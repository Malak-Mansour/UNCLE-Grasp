#!/bin/bash
# Test script to verify the TF fix for strawberry reachability

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "========================================================================"
echo "🔧 TESTING STRAWBERRY DETECTION REACHABILITY FIX"
echo "========================================================================"
echo ""
echo "This script will help you verify that the TF chain fix resolves"
echo "the 'unreachable' strawberry detection issue."
echo ""
echo "What was fixed:"
echo "  ✅ Uncommented pub_map_base_tf and pub_world_map_tf in arm_control.launch.py"
echo "  ✅ Rebuilt arm_control package"
echo ""
echo "========================================================================"
echo ""

# Check if source is needed
if [ -z "$ROS_DISTRO" ]; then
    echo "⚠️  ROS environment not sourced. Running:"
    echo "   source install/setup.bash"
    source "$WORKSPACE_ROOT/install/setup.bash"
fi

echo "📋 Test Checklist:"
echo ""
echo "1️⃣  Verify TF Chain is Complete"
echo "   After starting run_detection.sh and run_control.sh, run:"
echo "   $ ros2 run tf2_ros tf2_echo world camera_color_optical_frame"
echo ""
echo "   Expected: Should show transform with translation ~(0, 0, 0.3-0.5)"
echo "   If it says 'timeout', TF chain is still broken!"
echo ""

echo "2️⃣  Check Strawberry Detection Heights"
echo "   In run_detection.sh terminal, look for lines like:"
echo "   [INFO] [strawberry_detector]: object detected at: [X, Y, Z]"
echo ""
echo "   ✅ GOOD: Z values between 0.3 - 0.6m"
echo "   ❌ BAD:  Z values around 1.0m (still broken)"
echo ""

echo "3️⃣  Verify IK Solver Success"
echo "   In run_control.sh terminal, check for:"
echo ""
echo "   ❌ BEFORE FIX:"
echo "   [WARN] [arm_control]: something wrong solving inverse kinematics; code -101"
echo "   [WARN] [arm_control]: the object at position ... is not reachable"
echo ""
echo "   ✅ AFTER FIX:"
echo "   [INFO] [arm_control]: [FSM] from PERCEPT to APPROACH"
echo "   [INFO] [arm_control]: approaching..."
echo ""

echo "========================================================================"
echo "🚀 QUICK START GUIDE"
echo "========================================================================"
echo ""
echo "Terminal 1: Start detection system"
echo "  $ cd $WORKSPACE_ROOT"
echo "  $ bash run_detection.sh"
echo ""
echo "Terminal 2: Start arm control"
echo "  $ cd $WORKSPACE_ROOT"
echo "  $ bash run_control.sh"
echo ""
echo "Terminal 3: Verify TF chain (IMPORTANT!)"
echo "  $ source $WORKSPACE_ROOT/install/setup.bash"
echo "  $ ros2 run tf2_ros tf2_echo world camera_color_optical_frame"
echo ""
echo "Terminal 4 (Optional): Visualize detections"
echo "  $ python3 scripts/visualize_detections.py"
echo ""
echo "========================================================================"
echo ""

# Offer to generate TF frame tree
read -p "Would you like to generate a TF frame tree diagram? (y/n): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Checking if detection system is running..."
    
    if ros2 node list | grep -q "strawberry_detector"; then
        echo "✅ Detection system is running"
        echo "Generating TF tree..."
        
        cd "$WORKSPACE_ROOT"
        ros2 run tf2_tools view_frames
        
        if [ -f "frames.pdf" ]; then
            LATEST_FRAME=$(ls -t frames_*.gv 2>/dev/null | head -1)
            if [ -n "$LATEST_FRAME" ]; then
                echo "✅ TF tree saved to: $LATEST_FRAME"
                echo "   View with: evince frames.pdf (if generated)"
            fi
        fi
    else
        echo "❌ Detection system not running. Start it first with:"
        echo "   bash run_detection.sh"
    fi
fi

echo ""
echo "========================================================================"
echo "📊 EXPECTED RESULTS AFTER FIX"
echo "========================================================================"
echo ""
echo "Before Fix:"
echo "  Camera Z:        0.382m"
echo "  Strawberry Z:    ~1.05m  ❌ TOO HIGH!"
echo "  IK Status:       FAILED (code -100/-101)"
echo ""
echo "After Fix:"
echo "  Camera Z:        0.382m"
echo "  Strawberry Z:    0.3-0.6m  ✅ REACHABLE"
echo "  IK Status:       SUCCESS"
echo "  Robot Action:    APPROACH → GRASP"
echo ""
echo "========================================================================"
echo ""
echo "Need more help? Check REACHABILITY_FIX.md for detailed troubleshooting"
echo ""
