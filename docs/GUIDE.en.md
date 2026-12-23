# OpenMimic user guide

<a href="GUIDE.md">한국어</a> · <b>English</b>

For installation see [INSTALL.md](INSTALL.md) (Korean); for the overview see the [README](../README.en.md); for the Intel NPU see [INTEL.en.md](INTEL.en.md). This guide covers each screen and troubleshooting.
The screen switches between Korean and English with **☰ menu → 한국어 / English** at the top right. The screenshots show the Korean screen.

- [First setup — setup wizard](#first-setup--setup-wizard)
- [Try it without an arm — virtual arm](#try-it-without-an-arm--virtual-arm)
- [Using each screen](#using-each-screen)
- [Several arm sets](#several-arm-sets)
- [ROS2 connection](#ros2-connection)
- [Running on an Intel NPU](#running-on-an-intel-npu)
- [Servo health monitoring · power check](#servo-health-monitoring--power-check)
- [Screen language — 한/EN](#screen-language--한en)
- [Troubleshooting](#troubleshooting)

## First setup — setup wizard

**Robot › Setup wizard**. Choose the arm type and single/bimanual at the top, then click each arm box (four for bimanual); it resumes from the first unfinished step.
No step drives the motors — everything is checked **by moving the arm by hand**.

1. **Find port** — start watching and move only that arm by hand; the port that moved is suggested in green. ⚠️ Torque is off while watching, so support the follower
2. **Diagnose** — motor response · voltage · temperature · protection flags. If a motor is missing, run **motor ID setup** right there
3. **Calibrate** — SO-ARM101: move each joint slowly to its limits. OMX: one **Write factory values** button.
   An SO-ARM101 already calibrated on another PC can skip this with **Import from board**
4. **Verify** — if the 3D model moves together with the real arm when you move it by hand, click **Matches — done**

| Calibration (SO-ARM101) | Verify |
|---|---|
| ![](img/wizard_calib.png) | ![](img/wizard_verify.png) |

| OMX write factory values | OMX verify |
|---|---|
| ![](img/wizard_omx_factory.png) | ![](img/wizard_omx_verify.png) |

> ⚡ **Power first** — do not swap the follower and leader power adapters. Check the rated voltage on the servo label or kit spec
> (the STS3215 comes in separate 7.4 V and 12 V versions). If the voltage in the diagnose step differs from the adapter, stop there.
> On the SO-ARM101 the leader needs its adapter too — [Arm power](#arm-power)

For cameras, scan in **Robot › Ports & cameras → 3 · Cameras**; each device takes a thumbnail so you can see which camera is which before registering it.

### Arm power

On the SO-ARM101, plug in **both the adapter and USB-C** for every arm.

| Plugged in | What turns on | What you see |
|---|---|---|
| USB-C only | The board's USB chip | The port shows up, the motors do not answer |
| Adapter only | The motors | No port |
| **Adapter + USB-C** | Both | Works |

**Why the leader needs an adapter even with torque off** — torque off only stops the motor from pushing; it does not mean the servo is unpowered.
The circuit that measures and reports the angle is inside the servo, so without servo power there is no angle to read.
The 5V from USB-C is not connected to the servo power on the board.

**Adapter voltage** — the leader always uses 7.4V servos, so it takes the **5V** adapter. The follower takes 5V for 7.4V servos and 12V for 12V servos
([Seeed SO-ARM docs](https://wiki.seeedstudio.com/lerobot_so100m_new/)).

**When motors are missing**

1. Check that the arm's adapter is plugged into both the wall and the board, and that the voltage on its label is right
2. **With the power off**, check that the 3-pin cables are fully seated, in order: board → first motor → next motor
3. New servos may not have their IDs set yet — use **Motor ID setup** in the wizard's diagnose step
4. On the Seeed board with a green screw terminal (Servo Driver Board for XIAO), the 2-pin header on the front needs its jumper cap when you use USB-C
   ([Seeed board docs](https://wiki.seeedstudio.com/bus_servo_driver_board/))

> ⚠️ **Do not modify the board to feed USB 5V into the servo power.** If an adapter is later plugged into such a board, its power flows back into the PC's USB port and can damage the PC and the board.

## Try it without an arm — virtual arm

Press **Turn on virtual arm** at the top of **Robot › Ports & cameras** or the **Setup wizard** to try every step with an on-screen arm and cameras.
With a single SO-ARM101 you also get a task: pick up a cube and place it on the green square (other setups only move the arm).

1. **Control** — press **Turn on leader follow**, then **Auto demo** at the bottom: the virtual leader moves the cube and the follower copies it
2. **Collect** — with **Collect with auto demos** on, just press start. Only successful demos are saved, and it stops by itself at the target count
3. **Training · Rollout** — same as with a real arm. A rollout is logged as success or failure by checking whether the cube is on the green square

- While it is on, a purple **Virtual arm** mark stays at the top and a bar at the bottom. Your real-arm settings are kept separately and come back when you press **Turn off virtual arm** or restart OpenMimic
- Virtual datasets start with `virtual_` and cannot be continued or merged with real-arm data. Models trained on virtual data do not run on a real arm
- **Move by hand (simulated)** in the bar lets you practise the setup wizard and calibration. You can also imitate overheating or a voltage drop to see the automatic stop
- The cube task needs `mujoco`. On an older installation see [INSTALL.md](INSTALL.md) (Korean)

![Virtual arm](img/virtual.png)

## Using each screen

The four main tabs at the top follow the work order: **Robot · Data · Training · Rollout**. Sub-tabs appear right below the selected tab.

| Main tab | Sub-tabs |
|---|---|
| Robot | Setup wizard · Ports & cameras · Calibration · Control |
| Data | Datasets · Collect · Hub |
| Training | New training · Models |
| Rollout | — |

- Each list row shows one button (e.g. **Run** on a model); the rest, such as download, export and delete, are in the **⋯** menu at the end of the row
- Rarely used settings and long explanations are folded under **›**
- **Yellow buttons** (start collecting, start rollout, replay on the arm, turn on torque, turn on leader follow) energize or move the arm when pressed. A yellow strip also stays on top of the bar meanwhile
- **E-STOP** stays in the top bar on every tab, in red, while recording, rollout or replay is running. It **releases torque right where the arm is — support the arm, it may fall.** **Stop** during rollout first returns slowly to the start pose, then releases torque
- Screen brightness follows the device setting; **☰ menu → Light / dark screen** changes it and this browser remembers it
- The mat under the 3D arm is to scale — small squares 1 cm, bold squares 5 cm
- The top right has only the open **project** chip (robot model and single/bimanual; click for the project list) and the **☰ menu**
  (job list · 한국어/English · light/dark screen · fullscreen). **Port not set** appears when ports are empty, and **● job name** (click for its log) while a job such as collection or training runs.
  **Update available** appears when a new version is out — click it for the update command ([INSTALL.md](INSTALL.md#이미-설치된-기기-업데이트), Korean)
- If something has to be done first (e.g. no port set, no dataset), the start button on that screen is disabled and a **large button shows where to go**

### Robot › Ports & cameras

The **Setup wizard** guides the first connection; this screen is for registering cameras and detailed settings.

| Section | What it does |
|---|---|
| 1 · Robot model · Mode | SO-ARM101 / OMX, single / bimanual. Per-arm port · calibration id (3D placement is folded) |
| 2 · USB serial ports | Port scan, **Port watch** to tell leader from follower. Motor ID setup and arm check are in the folded sections (2b · 2c) |
| 3 · Cameras | Scan (thumbnails) · register, resolution · fps · format · **rotation** (camera mounted rotated) — use **MJPG** if several USB cameras on one hub drop out |
| 4 · Other | fps, default task. The folded **Advanced** holds robot_id · max move per step (`max_relative_target`) · calibration file location |

Changes take effect after **Save settings**. The folded **Advanced — manage configuration (environment) files** at the bottom is only for
working directly with the configuration files that each project creates automatically.

![Setup](img/setup.png)

### Robot › Calibration

Use it to calibrate on its own and to **manage calibration files**. ⚠️ Torque turns off when it starts — support the follower.
The folded **Calibration files** section below lists every arm file on this PC, with zip **Export / Import**. Remove unused files with **Delete** (a copy is kept as `.json.bak` in the same folder).

![Calibration](img/calib.png)

### Robot › Control

Manual control of the follower. It connects when you open the tab and turns torque off and disconnects when you leave.

- **Turn on torque**, then move with the sliders; **Leader follow** makes it follow the leader; **E-STOP** releases torque immediately
- Right after you turn on follow, the arm moves slowly to the leader's pose; once it has caught up, it follows quickly. Before turning it on, put both arms in a similar pose and clear the area
- Joints that cannot follow the command for more than a second (blocked · protection) and overheating are shown in red. Lagging slightly during fast motion is not flagged. With two arms, an arm whose torque did not turn on gets its own warning
- Moving to another tab or closing it turns torque off and disconnects — collection and rollout can only start after that

- To connect other software, open **ROS2 connection** in the panel — [ROS2 connection](#ros2-connection)

![Control](img/control.png)

### Data › Collect

Enter the collection settings and start. **Recording does not start by itself** — start it with a key while waiting.
The follower moves to the leader pose when you start: put both arms in a similar pose and clear the area. If the poses are apart it approaches at a limited speed, and recording begins once it has caught up.

| Key | Action |
|---|---|
| `Space` · `→` · `s` | Start recording (while waiting) / save and next (while recording) |
| `←` · `Backspace` · `r` | Discard and redo (while recording) |
| `Esc` | Finish collecting |
| `p` | Pause the auto start (during the reset time) |

- **Beeps** signal start, save and the last 3 seconds, so you do not need to watch the screen
- You can also **continue recording** into an existing dataset
- With a **Reset time (s)**, after each episode is saved (or discarded) you get that long to put the scene back, then the next recording starts automatically (the seconds left are shown, with beeps for the last 3). The first episode is started by hand; **Pause auto start** if you need more time. 0 keeps the manual start every time
- With **Compress video while recording** (on by default), saving an episode finishes almost immediately. Video is saved as H.264, which keeps the CPU load low (resuming an older AV1 dataset keeps AV1). Episodes with dropped frames (CPU could not keep up) are discarded
- The screen shows the actual **collect rate** (e.g. `29.8 / 30 Hz`) and warns when it is below the target — then the recorded time runs faster than real time
- If a camera cannot keep up with the target fps, the same frames are saved repeatedly, so a **Camera frame rate is low** warning appears with the camera name

| Collect settings | Collecting |
|---|---|
| ![](img/collect.png) | ![](img/collect_run.png) |

### Data › Datasets

The home screen. The **Getting started** guide at the top shows the remaining steps (it disappears when done or hidden); the dataset list is below.
Click a name to open the review screen — all cameras played on one clock, 3D playback and joint graphs.

- ← / → episode, Space play, **, / .** one frame, **X** mark bad → delete in bulk (edited in place; the original is backed up to `<name>_old`)
- **Replay on arm** — sends the actions of the selected episode to the follower again so you can check the recording on the real arm (0.25× · 0.5× · 1×).
  It moves slowly to the first pose before starting and back to the start pose at the end, and stops if the servo monitor sees a problem. **Stop** returns to the
  start pose and then releases torque; **E-STOP** releases torque where it is (support the arm). The leader arm is not used
- **Edit task** — change the task description of all episodes or of this episode (the original is backed up to `<name>_old`)
- **Merge datasets** — pick datasets with the same fps, robot, cameras and joints and make one new dataset (the originals are kept)
- The **⋯** at the end of a row has review · download · delete. Click the red **Not finalized · Repair** to repair an interrupted dataset. **Import** from another device is in the folded section below the list

| List | Review |
|---|---|
| ![](img/datasets.png) | ![](img/review.png) |

### Training › New training

Choose a dataset and a **policy** and train. Loss, grad norm and learning-rate graphs and **progress · time left** are shown live.

| Policy | When |
|---|---|
| **ACT** (default) | Around 50 demos, light and fast — runs on the Intel NPU |
| **ACT2** (experimental) | ACT with switchable image augmentation, chunk interpolation, DINOv2 backbone and flow head for comparison — runs on the Intel NPU |
| **Diffusion** | Tasks with several valid motions |
| **SmolVLA** | Fine-tunes a 450M pretrained model that uses the task description (language) (GPU recommended). Uses up to 3 cameras; camera names are matched automatically |

- A dataset/policy mismatch is flagged in red **before starting** (camera resolution, single/bimanual, etc.)
- Below it, the **estimated memory and training time** are shown — from this device's `tools_policybench.py` results if present, otherwise from reference measurements.
  Yellow when memory is tight for the VRAM/RAM, red when it may not fit — lower the batch ([POLICIES.md](POLICIES.md#학습-탭의-메모리--시간-예상), Korean)
- 10 episodes and a few thousand steps only check the workflow. For the arm to actually grasp, you need **about 50 demos** and enough steps (tens of thousands) — that takes long on an integrated GPU, so HF Jobs is recommended
- Choose **HF Jobs** under **Run on** to train on Hugging Face cloud GPUs (paid; the hourly price is shown in the list).
  Enter a Hugging Face token in **Data › Hub** first; check the Hugging Face pricing pages for the conditions (plan, payment method).
  Download the finished model in **Data › Hub**, convert it to OpenVINO and run it on this device's NPU
- Details per policy: **[POLICIES.md](POLICIES.md)** (Korean)

![Training](img/training.png)

### Training › Models

One card per trained model — steps, last loss, **real-arm success rate**, OpenVINO conversion status.
Each checkpoint has a **Run** button and **⋯** (OpenVINO convert · Export · Delete), each card has **Resume training**. **Import** a model from another device is in the folded section below the list.

![Models](img/models.png)

### Rollout

Choose a checkpoint and run autonomously. Before starting, cameras and joint count are compared with the current setup and a mismatch is blocked before the arm moves.

- Live view: cameras · 3D arm · measured/commanded/difference per joint · control period · inference time
- Press **Success (S) / Fail (F)** for each attempt to build up a success rate per checkpoint
- On failure, the log is analysed for a **Likely cause** (motor not responding · overload · port · camera · calibration, etc.)

| Start | Running |
|---|---|
| ![](img/rollout.png) | ![](img/rollout_live.png) |

### Projects · Hub · Jobs

Open projects from the project chip at the top right, the hub from **Data › Hub**, and jobs from **☰ → Jobs**.

- **Projects** — groups one task (task description, its own environment, datasets, models). A new project creates an empty environment with the same name
  (only robot model and single/bimanual are set; ports and cameras are empty; calibration ids are project-specific such as `<project>_follower`)
  and takes you to the setup wizard to connect from scratch. Opening a project switches to its environment, other screens show that project,
  and new datasets and models are added to it automatically. Deleting a project deletes its environment too (datasets, models and calibration files are kept).
  Everything else works without one.
- **Hub** — exchange with the Hugging Face Hub: login (token), upload datasets, download datasets and models, check and cancel **HF Jobs cloud training**.
- **Jobs** — background jobs such as collection, training and rollout. Click an ID for its log, **Stop** a running one. Only the 10 most recent finished jobs are shown open; **Clear finished job records** keeps training, rollout and conversion records (the Models page uses them) and removes the rest.

| Projects | Hub |
|---|---|
| ![](img/projects.png) | ![](img/hub.png) |

## Several arm sets

Calibration files are saved under the **calibration id**. Give each set a different id and the files never mix.
The easiest way is a separate **project** per set (bench) — each project gets its own calibration ids and configuration, and opening the project switches to that set.
To split them within one project:

1. Label the arms (e.g. `b2`), change the calibration id in **Robot › Ports & cameras → 1 · Robot model · Mode** to something like `b2_follower_left`, then **Save settings**
   - Changing only the id of the same arm (same port) **copies the existing calibration file to the new name** automatically
   - For bimanual, the left and right arm of the same role must share the prefix (`b2_follower` + `_left` / `_right`)
2. Save this configuration as e.g. `bench2` in the folded **Advanced — manage configuration (environment) files** at the bottom of the same screen — from then on, switching the configuration uses that set's files
3. To move to another PC, use **Robot › Calibration → Calibration files → Export (zip)** → **Import** on the other PC. For SO-ARM101 you can also move just the arm and use **Import from board**

## ROS2 connection

Open **ROS2 connection** in **Robot › Control**. The PC running OpenMimic does not need ROS2 installed, and it can be turned on in Windows too.
On the ROS2 side (an Ubuntu PC, for example), use the same network and set `ROS_DOMAIN_ID` to the **Team number** on the screen.

| Switch | Topic | Content |
|---|---|---|
| **Publish to ROS2** | `/joint_states` (`sensor_msgs/JointState`) | Joint angles (rad, 30 times a second) — RViz · `ros2 topic echo` |
| **Accept ROS2 commands** | `/joint_commands` (`sensor_msgs/JointState`) | The follower moves to `name` and `position` (rad) |

```bash
export ROS_DOMAIN_ID=0          # the team number on the screen
ros2 topic echo /joint_states
ros2 topic pub --times 5 -r 5 /joint_commands sensor_msgs/msg/JointState "{name: [shoulder_pan], position: [0.3]}"
```

- ⚠️ **Accept ROS2 commands** turns torque on, and **anyone on the same network with the same team number can move the arm**. Give each team its own number and clear the area first
- The same speed limit and joint limits as the sliders apply. It turns off on **E-STOP**, torque off, a servo fault or when the tab closes, and cannot be used together with leader follow
- Joint names are the ones on the screen (`shoulder_pan` … `gripper`). Two arms get a `left_` · `right_` prefix
- It works only while the Control tab is open, and with the virtual arm too
- Send a command more than once. `--once` can finish while the two PCs are still finding each other, and the command is lost
- If another PC does not see it, check in order — ① the team number on both ② the same router (guest Wi-Fi and client isolation do not work) ③ `python.exe` allowed for private and public networks in the Windows firewall ④ if Wi-Fi was connected later, turn **Publish to ROS2** off and on

![ROS2 connection](img/ros2.png)

## Running on an Intel NPU

On an Intel Core Ultra PC, setup, collection and review work the same, and **ACT · ACT2** models are converted to OpenVINO to run on the **NPU**.

1. Training — train on this PC's integrated GPU (XPU, slow), or import a model trained on HF Jobs (cloud) or an NVIDIA device with **Training › Models → Import a model from another device**
2. **Training › Models → OpenVINO convert** (FP16 · INT8) — shows error and inference time for each of NPU · GPU · CPU
3. **Rollout → inference engine: OpenVINO · NPU** — device/precision combinations that failed to compile or showed **large error** in the conversion table are blocked before running

Details and measurements: **[INTEL.en.md](INTEL.en.md)**

## Servo health monitoring · power check

OpenMimic watches the points where low-cost servo arms actually fail: swapped adapters, overheating and power sag.

- **Power check before starting** — when Control, Collect or Rollout starts, the servo voltage of each arm is read.
  - **Blocked**: 12V on an SO-ARM101 leader (adapters swapped), or above the servo's own voltage limit
  - **Warning**: follower on 5V, out of range, or very different from last time
- **Monitoring while running** — the follower's temperature, voltage and protection flags are read every second.
  - **Rollout**: **stops automatically** (same as the stop button) near the servo temperature limit, on a large voltage drop or a servo protection trip
  - **Collect**: under the same conditions, the episode being recorded is discarded and collection ends
  - **Control**: torque stays on so the arm does not drop; only leader follow and sliders stop
- Only the limits stored in the servo and sourced values are used — details in [DEVELOPMENT.md](DEVELOPMENT.md) (Korean)

## Screen language — 한/EN

**☰ menu → 한국어 / English** at the top right switches Korean ↔ English. Text you type yourself (task descriptions, etc.) is not translated.

![English screen](img/english.png)

## Troubleshooting

| Symptom | Check |
|---|---|
| No port shown | Replug USB; did you log in again after installing (`dialout` in `groups`). On Windows, check that it appears under **Ports (COM & LPT)** in Device Manager and the driver (CH340/CH343 · CP210x) |
| The port shows up but the motors do not answer | Check that the arm's **adapter** is plugged in — on the SO-ARM101, USB-C alone does not power the motors, not even on the leader ([Arm power](#arm-power)) |
| Link drops or torque is lost while following | Even if the **arm check** passes at rest, the supply can dip when several joints move together. Check the cables on both sides of the motor named on the Control tab (power off first) and the adapter's voltage and current rating, then leave the Control tab and open it again |
| Windows: `'pwsh' is not recognized` | PowerShell 7 is not installed — use `powershell`, or `OpenMimic.bat` |
| Windows: script blocked (execution policy) | Prefix it like `powershell -ExecutionPolicy Bypass -File .\openmimic.ps1 start`, or use `OpenMimic.bat` |
| Windows: other PCs or tablets cannot connect | Allow it in the firewall prompt shown at first start — or allow Python in Settings → Privacy & security → Windows Security → Firewall |
| Windows: camera does not open | Settings → Privacy → **Camera**: allow desktop apps; check that no other program (video calls etc.) is using it |
| Windows: collect rate warning | Camera format MJPG, spread cameras over different USB ports. If still low, the real-time scan exclusion in [INSTALL.md](INSTALL.md) |
| Arms or cameras swap after a reboot (Windows) | Boards and cameras without a serial number follow the **USB socket** they are plugged into — always use the same socket. If cameras only show up by number, `pip install pygrabber` |
| "No calibration file" | Setup wizard step ③ or Robot › Calibration. For a file from another PC, Robot › Calibration → Calibration files → Import |
| No 3D view | The 3D library ships in the repo's `vendor/` folder, so no internet is needed. Check that the browser supports WebGL (hardware acceleration on) |
| Using it without internet | Once installed, setup · collect · training · rollout all work offline (the install also downloads ACT's ResNet18 ImageNet weights). Only optional features need internet the first time — the SmolVLA pretrained model, ACT2's DINOv2 backbone, HF Jobs and the Hub. If the web fonts cannot be loaded, system fonts are used |
| Several cameras drop out | Robot › Ports & cameras → Cameras **format** to MJPG, and plug cameras into the PC's own ports |
| "Another job is running" / "Running: manual-control" | The Control tab is open (also on another device or browser — closing it releases the arms), or collection · port watch · calibration is running — finish it in ☰ → Jobs. Training only blocks collection and rollout; setup, calibration, control and switching projects work during training |
| Collection ends right after starting | Read the error and log left on the collection screen. A new dataset with no saved episodes is removed automatically, so you can start again with the same name |
| Dataset shows "not finalized" | Click the red **Not finalized · Repair** in the dataset list (datasets interrupted while resuming a collection show up here too) |
| Rollout ends immediately | **Likely cause** on the Rollout screen and the log |
| "The policy uses camera …" / "joint count …" | Camera names or single/bimanual differ from training — make **Robot › Ports & cameras** match training |
| Screen looks wrong after an update | `./openmimic.sh restart` (on Windows `OpenMimic.bat restart`) + hard refresh in the browser (Ctrl+Shift+R) |
| "The calibration folder is not the install folder …" at the top | It was started without `activate.sh`. Stop it and start again with `./openmimic.sh start` (on Windows `OpenMimic.bat`) |
| "Power check failed — not started" | The leader and follower adapters are swapped or the voltage is outside the servo limit. **Disconnect power first** and check the adapter labels |
| "Stopped automatically due to a servo fault" | For overheating, let it cool and look for jams or overload; for a voltage drop, check the adapter current rating and connectors |
