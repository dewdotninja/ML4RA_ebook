# Preface

*Machine Learning for Robotics and Industrial Automation: From classical models to deep and reinforcement learning, with PyTorch and scikit-learn*

A model scores 99% on its validation data. Should you connect it to the machine?

In Chapter 1, a bearing-fault detector earns that score and then falls to 62% on new conveyor drives. It had learned how heavily the conveyors were loaded, because in its training log the faulty drives also happened to be the heavily loaded ones. Nothing in the validation score gave this away. A little physics, and one well-chosen test, did.

This book teaches machine learning to people who build, control and maintain machines. It covers the methods you would expect, from logistic regression to transformers and reinforcement learning. It spends as much effort on a second question: how would you know if your model were wrong?

## Why I wrote it

The book grew out of my course on machine learning for robotics and automation. Previously, I taught the course using *Machine Learning with PyTorch and Scikit-Learn* by Raschka, Liu and Mirjalili, a broad general text, and the order of topics here still owes something to it. But that book was published in 2022, and parts of it have dated. Its classic examples are also irises, wines and house prices. My course needed bearings, grippers, spindles and quadrotors, and it needed the questions that come with them: what the sensor really measures, what a wrong answer costs, and what happens when the lamp above the camera is replaced.

So every chapter here starts from an engineering problem, and the method comes in because the problem needs it.

## Is this book for you?

**It is written for you if** you are a student or practising engineer in robotics, mechatronics, manufacturing, control or a related field, and you want to use machine learning on real equipment and be able to defend the result.

**You will need:**

- working Python, including basic NumPy;
- linear algebra at the level of matrix–vector products, partial derivatives and the chain rule, and introductory probability and statistics;
- for Part IV, Newton's second law and some classical control. Chapter 15 uses the most: Laplace transforms, PID, and gain and phase margins.

**You do not need** any earlier machine learning, deep learning or reinforcement learning. You do not need a GPU or a robot either.

**Another book may suit you better if** you want:

- proofs and learning theory. The derivations here are the ones that help you use or debug a method;
- a course on large language models, or on computer vision beyond classification. Object detection, segmentation and 3-D perception are not covered;
- a manual for ROS 2, a robot simulator or a particular robot. Chapter 17 sketches a ROS 2 node, but the book's own simulators are short pieces of Python;
- case studies on data recorded in a real plant. The data here are simulated, for reasons given below.

## What is inside

| Chapter | The problem it works on |
|---|---|
| **Part I. Foundations** | |
| 1. Machine Learning Next to Control and Estimation | An early-warning alarm for conveyor bearings |
| 2. Data from Machines | From raw vibration to a trustworthy table, for a fleet of machines |
| **Part II. Classical ML on sensor data** | |
| 3. A Tour of Classifiers | Sorting washers, nuts and bushings on a conveyor |
| 4. Regression | Predicting spindle power on a CNC mill; friction in a robot joint |
| 5. Ensemble Learning | Diagnosing wear in a robot's wrist gearbox |
| 6. Compressing and Grouping Machine Data | Finding operating modes and anomalies without labels |
| 7. Honest Evaluation and Tuning | Predicting failed grasps before the gripper closes |
| **Part III. Deep learning for robot signals and images** | |
| 8. Neural Networks and PyTorch | Learning the inverse dynamics of a two-link arm |
| 9. Training Craft | Docking and energy use in a fleet of warehouse vehicles |
| 10. CNNs for Visual Inspection | Inspecting solder joints on an assembly line |
| 11. Sequence Models | Part quality from a machining cycle; heading, terrain and slip on a rover |
| 12. Attention and Transformers | The same machining cell; a rover that recognises where it has been |
| **Part IV. Learning to act** | |
| 13. Reinforcement Learning Foundations | Routing a vehicle to a loading dock; holding a quadrotor's altitude |
| 14. Deep Reinforcement Learning for Robot Control | Hovering a planar quadrotor with DQN, PPO and SAC |
| 15. Reinforcement Learning for PID Tuning | Tuning one loop, then a whole family of plants |
| 16. Imitation Learning and Robot Foundation Models | Learning to pass through a doorway from demonstrations |
| **Part V. From notebook to factory** | |
| 17. Deployment and Sim-to-Real | A defect classifier that is perfect in simulation and fails on the factory camera |
| 18. Responsible Machine Learning | A maintenance model that scores 0.979 and should never be deployed |

## What makes it different

**It looks for the right answer given for the wrong reason.** Fourteen of the eighteen chapters (all but Chapters 3 to 6) include a section called "The decisive experiment": a test designed to expose a model that has learned a shortcut. Sometimes the chapter runs it, and sometimes part of it is left to you. In Chapter 16, giving a robot policy one more input cuts its prediction error almost three-fold and its success rate from 92% to 7%. In Chapter 17, five networks that score 100% in simulation score between 29% and 44% on the factory camera.

**It treats classical engineering as a serious competitor.** Learned models are compared with physics, PID and simple baselines, and they do not always win. In Chapter 4, five features built from cutting physics beat a random forest. In Chapter 15, an ordinary optimiser tunes a single PID loop with far fewer experiments than reinforcement learning. Knowing when not to use a method is part of knowing the method.

**Every chapter is a program you can run.** Each one is a Jupyter notebook that holds the text, the code and the results together. The data are generated inside the notebook from physical models with fixed random seeds, so there is nothing to download for the case studies. Simulated data also let us know the true mechanism, and so check what a model has really learned. The price is that they are cleaner than a real plant. Treat the numbers as lessons about method, not as performance to expect on your own line.

## How to read it

Read Chapters 1 and 2 first, whatever your goal, and do not skip Chapter 7. After that, choose a path:

- **The full course:** all eighteen chapters in order.
- **Condition monitoring and process data:** Chapters 1 to 7, then 17 and 18. Add 8, 9 and 11 when you want to work on raw signals.
- **Visual inspection:** Chapters 1, 2, 7, 8, 9, 10, 17 and 18.
- **Robot learning and control:** Chapters 1, 2, 7, 8 and 9, then 13 to 16, then 17 and 18. Skim Chapter 10 before Chapter 17, which uses a convolutional network.

Each chapter opens with its learning objectives and closes with a summary and exercises. Some of the exercises ask you to change the simulated machine and see what breaks. They are a good place to start, because on a real machine that experiment is expensive.

## Running the notebooks

You need Python with NumPy, pandas, SciPy, Matplotlib, scikit-learn and, from Chapter 8, PyTorch. Section 1.8 shows how to set this up. A few cells use optional packages, and the chapter says so where they appear. The chapters were run on Python 3.13, and each notebook prints the library versions it used.

Everything runs on an ordinary CPU. The early chapters take a minute or two at most, and the longest, Chapter 12, takes about 25 minutes. Results from trained networks can differ on your machine, sometimes by more than you would like. Chapter 10 shows how much, and many of the later results are therefore repeated over several seeds.

The lectures and labs of the original course are at [github.com/dewdotninja/mlpi2026](https://github.com/dewdotninja/mlpi2026). The labs are numbered by lecture, not by chapter. Several chapters name a matching lab in their opening box.

## Before you begin

Machine learning does not replace the engineering you already know. It sits next to it, and it is at its best when you bring that knowledge along: what the sensor measures, what the physics allows, and what a mistake would cost. If you finish this book able to build a good model, I will be pleased. If you also find yourself asking what else could explain a good score, it will have done its job.

**Varodom Toochinda**

> Department of Mechanical Engineering
> <br>Faculty of Engineering, Kasetsart University

<div align="center">
<img src="https://raw.githubusercontent.com/dewdotninja/sharing-github/refs/heads/master/dewninja_logo50.jpg" alt="dewninja"/>
</div>
<div align="center">dew.ninja 2027</div>

