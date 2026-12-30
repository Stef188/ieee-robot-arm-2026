# Two SO-101 arms that sort, pour and fold 🤖

Code, models and notes from team **TORC** (Rares-Stefan Mihai, team leader, and Peter John Kernohan, Maynooth University)
for the AI Arm Challenge at the **IEEE Global Robot Championships, Malta, November 2026**.

🏆 **3rd place overall** · **2nd place in Game 1** (pick-and-place sorting)

```
top camera ──► perception ──► decision ──► GraspNet ──► grip check ──► drop into bin
(D405)         colour, centre,  which block,   position →      jaw position
               angle, shape     which arm      joint angles
```

<img src="docs/images/teleop.webp" width="640" alt="Two SO-101 arms being driven by teleoperation">

*Teaching by demonstration: the two follower arms copy a person moving the leader arms.*

| What the robot sees in the lab | The same system at the venue |
|---|---|
| <img src="docs/images/vision.jpg" width="420"> | <img src="docs/images/venue.jpg" width="420"> |

Contents: [Results](#results) · [The games](#the-games) · [How sorting works](#how-sorting-works) ·
[What we learned](#what-we-learned) · [Running it](#running-it) · [Repository layout](#repository-layout) ·
[Future work](#future-work)

## Results

Measured on the real arms:

| task | method | result |
|---|---|---|
| Sort by colour | hybrid system | 86% of blocks into the right bin |
| Sort by shape | hybrid system | 82% |
| Pour rice | ACT | 98% success with the cup within 5 cm of the trained area, 87% within 8 cm |
| Pour rice | SmolVLA | 3 of 12 pours |
| Fold cloth | ACT | first fold in 67% of attempts, second fold never completed |

## The games

| game | task | approach |
|---|---|---|
| 1.1 | Sort 32 printed blocks by colour | camera + GraspNet |
| 1.2 | Sort by shape (cube, cylinder, dodecahedron, pentagonal prism) | camera + ShapeNet + GraspNet |
| 1.3 | Sort while the judges move bins and blocks | camera + GraspNet + a drop model for moved bins |
| 2 | Two-arm pouring and cloth folding | imitation learning (ACT) |

## How sorting works

1. **See.** An overhead Intel RealSense D405 finds every block and bin by colour, with each block's true centre and rotation.
2. **Decide.** Rules pick the next block and arm. Both arms work at once, and a block one arm cannot reach is handed to the other.
3. **Reach.** **GraspNet** turns the block's position into joint angles: an ensemble of 5 small networks (415 parameters each, written in NumPy), trained on 169 grasps extracted from our own demonstrations. A geometric model sets the shoulder pan, and a simple fit takes over where the network is outside its data.
4. **Check.** The gripper's jaw position confirms that it is holding a block.
5. **Recognise** (shape round). **ShapeNet**, three compact CNNs trained on 1,710 labelled crops: 79% accuracy in cross-validation, 91% when confident. Blocks are placed by expected points, since a wrong bin costs points.
6. **Place.** The arm drops into the bin, using a model fitted to 1,053 demonstrated drops when the bin has moved.

| Where each arm grasped in the demonstrations |
|---|
| <img src="docs/images/grab_map.jpg" width="500"> |

## What we learned

We started with end-to-end policies (ACT and SmolVLA). They looked good offline but missed blocks on the real arms
as soon as objects left the demonstrated area, and the competition moves them on purpose. Three days before the
competition we split the problem: measurable perception and geometry for what they do well, small learned models for
what only data can resolve.

- A better offline error (1.96° → 1.38°) made the real arms **worse**. We only trusted results measured on hardware.
- Every run was logged and photographed, and each working version was saved as a runnable snapshot: 49 in total.

## Running it

The code was written for our two SO-101 follower arms, a D405 overhead and a Windows laptop (no GPU needed to sort).
It uses [LeRobot](https://github.com/huggingface/lerobot), PyTorch, NumPy, OpenCV and pyrealsense2.
Set your serial ports and cameras in [`config.bat`](config.bat).

| launcher / script (in `code/`) | what it does |
|---|---|
| `CHECK_BINS.bat` | camera only, checks which arm serves which bin |
| `SORT_FAST.bat` | colour round |
| `SORT_SHAPE.bat` | shape round |
| `SORT_DYNAMIC.bat` | moving bins and blocks |
| `train_grasp_net.py` | retrains and evaluates GraspNet |
| `train_shape_net.py` | retrains ShapeNet |

## Repository layout

| folder | contents |
|---|---|
| [`code/`](code) | perception, models, sorter and launchers |
| [`Game_01_Round_01/`](Game_01_Round_01), [`Game_01_Round_02/`](Game_01_Round_02) | data, weights and training notes for sorting |
| [`Game_02_Round_01/`](Game_02_Round_01), [`Game_02_Round_02/`](Game_02_Round_02) | pouring and folding scripts and notes |
| [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) | full architecture, datasets, training and evaluation |

**Trained ACT models:** [download from the release](https://github.com/Stef188/ieee-robot-arm-2026/releases/tag/models-v1). Raw datasets are too large for GitHub and are available on request.

## Future work

- Record demonstrations over a wider area, so the learned workspace grows.
- Make grasps at the edges as reliable as those in the middle.
- Replace colour thresholds with perception that copes with changing light.
- Improve the grip on tall shapes.

## Acknowledgements

Department of Electronic Engineering, Maynooth University (lab space, cameras, cabling), ÉireBotics (arms),
the IEEE Maynooth Student Branch and the IEEE UK & Ireland Section.
