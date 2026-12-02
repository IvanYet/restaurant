# Restaurant (RoboCup@Home 2025 §6.3): waving customer + drive to them

Part B+C of the Restaurant plan (28 Nov 2026). It doesn't take orders yet.

## How it works
1. The robot stands at the bar and watches. The **first waver it sees** is served first.
2. The wave is detected by the teammate's `wave_logic_v2`: wrist above the shoulder, held for about 0.5 s, with at least 2 side-to-side swings.
3. The chest point comes from D455 depth (teammate's `depth_localizer_v3`). It's converted to the **map** with TF, and the median of about 1 s of readings is used.
4. A photo card is saved and shown ("I SAW YOU WAVING"), which is the referee proof for the detection points.
5. With `--go`, the robot also moves:
   - It looks around once in 60° steps and picks the **watch direction**, the heading with the most people.
   - It watches for 6 s. If nobody waves, it turns 60° and watches again. Turns use **our own slow turn** (max 0.3 rad/s, gentle start), not Nav2's spin. It pauses while anything is within 0.35 m of the LiDAR, and gives up after 5 s blocked.
   - It parks **0.9 m before the customer**, facing them. If that spot is blocked in the costmap, it slides around the customer in 20° steps. A spot is free when the robot's centre isn't in collision (Nav2's own rule). If Nav2 can't reach a spot, it tries the next one, up to 3.
   - On arrival it checks that a person is at the saved spot. If not, it says "please wave again".
   - Then it goes back to the bar, facing the watch direction.

## Files
| File | What |
|---|---|
| `caller_watch.py` | ROS node: camera → wave → map spot → photo; `--go` adds the look/drive/return loop |
| `caller_core.py` | Pure logic: position median, caller queue (first seen), parking spot, arrival check |
| `teammate_vision/` | Teammate's code from `Restaurant Task Files.zip` (3 Nov), **unchanged**: wave_logic_v2, depth_localizer_v3, customer_calls_v2 + their wave tests |
| `models/yolo11n-pose.pt` | Pose model, copied from Help Me Carry |
| `tests/` | Offline tests |

## Run
The Help Me Carry robot stack must be running: SLAM, Nav2 and D455 on domain 42. Use this command, replugging the wheel ESP32 first:

```bash
cd "/home/hao/Desktop/help me carry/task2_with_nav/task2_with_nav" && source ros_env.sh && ros2 launch task2_follow online_slam_nav.launch.py lidar_port:=/dev/serial/by-id/usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_56762bd8f2fced118c5dacfbf8a91825-if00-port0 esp_port:=/dev/esp_wheels
```

Test 1: the robot stays still. Wave about 2–5 m in front of it and compare the printed map spot with where you stand.

```bash
cd ~/Desktop/restaurant && source "/home/hao/Desktop/help me carry/task2_with_nav/task2_with_nav/ros_env.sh" && python3 caller_watch.py --view
```

Test 2+: the robot moves. Stay at the E-stop.

```bash
cd ~/Desktop/restaurant && source "/home/hao/Desktop/help me carry/task2_with_nav/task2_with_nav/ros_env.sh" && python3 caller_watch.py --view --go
```

Options: `--watch-s 6`, `--turn-deg 60`, `--stand-off 0.9`, `--max-spots 3`, `--no-voice`, `--imgsz 640`.
Vision options (29 Nov): `--device 0|cpu` (default: GPU if present), `--max-age 0.4` (drop older camera frames), `--max-depth-gap 0.02`, `--kp-conf 0.48`, `--always-locate` (show every person's map spot in the view).

**Live view (29 Nov):** a background thread runs pose on the GPU (about 28 of 30 frames/s, 15 ms each). The window always shows the **newest** camera frame, with the v3.1-style **pose skeleton** (shoulders, arms, wrists), each person's wave state, the pose time and the vision fps, plus WATCHING / CHECKING / MOVING. It stays live while the robot drives. Depth and the map position are only computed while locating a caller or checking on arrival, with one non-blocking map lookup per frame.

**Wheel watchdog:** if odometry stops for 1.5 s while turning or driving, the robot stops, says it has a wheel problem and the program exits (USB drop). Restart the robot stack after replugging.

**Stopping:** press Q in the view window, Ctrl+C, close the terminal, or `kill` it. Every way **cancels all Nav2 goals and waits for Nav2 to confirm**, then sends a zero speed. Don't pipe the output into `grep`: Ctrl+C would then kill the pipe and hide the log.

Output goes to `~/.ros/restaurant/<run>/`: `callers.json` plus the photos. **The photos show people**, so delete them after tests. It's also published on `/restaurant/callers` (JSON).

## Offline tests
```bash
cd ~/Desktop/restaurant && PYTHONNOUSERSITE=1 python3 -m pytest -q tests teammate_vision/tests -p no:cacheprovider
```

## Not done / not verified
- **Nothing has been run on the robot yet.**
- The wave detection was only tested by the teammate with a still camera. We watch with the base still, and the detector is reset after every move.
- Pose range is probably about 4–5 m. Test far tables early.
- Wavers are not watched while driving; they are only remembered when seen at a watch stop.
- Order taking is not built: the robot waits 5 s and returns.
- Help Me Carry and receptionist are not modified. Voice uses the Help Me Carry copy of Piper, read-only.


## Table avoidance (29 Nov, restaurant only)
The robot hit table legs. The LiDAR (about 26 cm up) sees thin legs only as a few dots and never sees the tabletop. So:
- `table_core.py` finds flat **tabletop** patches in the D455 depth, 0.55–1.15 m above the floor. The idea comes from the teammate's v7A geometry; TF gives every point's height, so no floor calibration is needed.
  - Walls and standing people are rejected because their points spread over many heights. The flatness limit grows with distance, to allow for depth noise.
  - LiDAR points within 0.4 m of a tabletop count as its **legs**.
  - The whole area (tabletop + legs, plus 5 cm) becomes **no-go**. It's kept for the run once seen twice.
- **Raised obstacles (added after the live test):** from 0.95 m the camera sees a table 1.5–3 m away mostly **edge-on** (front edge, sides), not its flat top. So any 5 cm cell with depth points **0.30–1.30 m high** (above the LiDAR plane, within 3 m, not the robot itself) is also no-go.
  - Such a cell is **cleared** again when the camera sees floor there with nothing above it, for example after a person walks away.
  - Floor under a tabletop is hidden from the camera, so tables stay blocked.
- `table_mapper.py` publishes the no-go cells on `/restaurant/table_cloud`.
- `config/nav2_restaurant_params.yaml` is a **copy** of the follow-me Nav2 settings with one extra `table_layer` in both costmaps. **The follow-me settings are not changed.**
- `launch/restaurant_nav.launch.py` is the same robot stack as `online_slam_nav.launch.py`, but with the restaurant Nav2 settings, and it also starts `table_mapper.py`.

Start the restaurant stack (instead of the follow-me launch):
```bash
cd "/home/hao/Desktop/help me carry/task2_with_nav/task2_with_nav" && source ros_env.sh && ros2 launch ~/Desktop/restaurant/launch/restaurant_nav.launch.py lidar_port:=/dev/serial/by-id/usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_56762bd8f2fced118c5dacfbf8a91825-if00-port0 esp_port:=/dev/esp_wheels
```
Check tables without driving: `python3 table_mapper.py --debug` prints every table patch it sees. In RViz, add the PointCloud2 `/restaurant/table_cloud`.
