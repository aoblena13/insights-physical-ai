\# Week 1 Notes



\## Day 1 - Environment Setup and Random Robot



\### What I Did

\- Set up the Python environment and installed the required packages.

\- Verified that all required packages imported successfully.

\- Ran the FetchPickAndPlace environment.

\- Ran the robot using random actions.

\- Inspected the action and observation spaces.



\### What I Learned

\- Environment: Whole simulated setup (arm, gripper, physics, test rules, reward function)

\- Action: Command sent to environment to control the robot

\- Observation: Info the environment gives back on its current state

\- Reward: Feedback on how well the task is being accomplished

\- Episode: One complete attempt at a task

\- Step: Sends the action to the environment



\### Results / Observations

\- Action space:

* Observation space:

&#x20; print("Action space:", env.action\_space)

&#x20; print("Observation space:", env.observation\_space)

&#x20; print("Observation keys:", observation.keys())

\- Observation keys: observation, achieved\_goal, desired\_goal

\- What I observed when the robot ran: Robot was not listening to feedback and moved randomly.



\### Problems / Errors

\- Problems I encountered: Window closed too quickly to properly observe

\- How I fixed them: Changed the range from 100 to 1000



\### Questions / Things I Still Don't Understand

\-Slightly iffy on everything that encapsulates the environment





\## Day 2 - Scripted Robot Control



\### What I Did

\- Shifted the robot arm manually one at a time (each axis and gripper options)



\### What I Learned

\- Magnitude doesn't respond to physical displacement in sim environment



\### Results / Observations

\- Positive X: Away from the arm, large magnitude (past the table)

\- Negative X:towards the arm, large magnitude (arm collided with itself)

\- Positive Y: Moved towards the right back (picture in notebook)

\- Negative Y: Moved forwards opposite to positive Y

\- Positive Z: Moves upwards off the table

\- Negative Z: Runs into the table

\- Gripper positive: Open gripper

\- Gripper negative: Closed gripper



\### Problems / Errors

\- Window closed shortly

\- How I fixed them: Changed the range to 1000 again, tried using command prompt "Press enter to close the program" and also tried using time.sleep() and both led to program crashing



\### Questions / Things I Still Don't Understand

\- Why was it engineered to work off normalized command instead of what is physically there?





\## Day 3



\### What I Did

* Run various tests under run\_scripted\_robot.py to label what each indices represented



\### What I Learned

\-End effector is the gripper

\-Robots work through relative positioning (ex: where is the block vs where is the block relative to the gripper?)

\-End effector position relates to where the gripper is, the state accounts for open vs closed
-Unwrapped gave a lot of information about indices + meanings



\### Results / Observations

\-Located in docs under indices-mapping



\### Problems / Errors

\-Had to adjust the observation code foor before and after to compare data



\### Questions / Things I Still Don't Understand

\-Want to play around with magnitude of command control





\## Day 4



\### What I Did

\-Recorded end effector positions at each simulation step

\-Recorded step number and time @ 25Hz

\-Organized data into Pandas DataFrame and saved trajectory data to a CSV file

\-Used Jupyter notebook to plot position vs time using a 3d plot



\### What I Learned

\-Trajectory is not straightforward! 

\-Commanded action doesn't describe how the robot will physically move

\-Higher sampling rate provides more data but costs more compute



\### Problems / Errors

\-Didn't realize I had to use two prompt windows to keep JupyterLab open simultaneously

\-Accidentally stopped Jupyter server once and restarted it

\-Had to adjust the relative path to load trajectory CSV from notebook (used pd.read\_csv("../data/processed/trajectory.csv")) rather than using path from project root)



\### Questions / Things I Still Don't Understand

\-





\## Day 5



\### What I Did

\-Reviewed the course of week 1!



\### What I Learned

\-Action tells robot what to do

\-Observation is the info an agent is allowed to see

\-True physical state can contain more information than the observation



\### Questions / Things I Still Don't Understand

\-





\## End-of-Week Summary



\### Biggest Things I Learned

\-Command describes what the robot was asked to do, but physical data tells us what actually happened 



\### What I Can Do Now That I Couldn't Do Before

\- Set up and activate a Conda Python environment for a robotics project.

\- Install and verify robotics and machine-learning Python packages.

\- Navigate and work with the project repository from the command line.

\- Run a MuJoCo/Gymnasium Robotics simulation.

\- Create and reset a `FetchPickAndPlace-v4` environment.

\- Send random actions to a simulated robot.

\- Send specific scripted X, Y, Z, and gripper commands to the robot.

\- Understand the difference between actions, observations, states, rewards, steps, and episodes.

\- Inspect the robot's observation data and identify what the different observation indices represent.

\- Identify end-effector position, block position, relative position, gripper state, rotation, and velocity information.

\- Record the robot's XYZ position at every simulation step.

\- Convert simulation steps into time using the 25 Hz control frequency.

\- Organize recorded experiment data using a Pandas DataFrame.

\- Save experiment data to a CSV file and load it again later.

\- Use JupyterLab to analyze recorded robotics data.

\- Plot X, Y, and Z position versus time.

\- Plot a robot's 3D end-effector trajectory.

\- Use trajectory data to see how the robot actually moved compared with how it was commanded to move.

\- Understand why sampling rate matters when recording physical robot data.



\### Things I Still Need to Understand

\-



\### Files / Code Created This Week

\- `README.md` - Describes the project and its central question.

\- `requirements.txt` - Records the Python packages used in the project.

\- `.gitignore` - Specifies files and folders that Git should not track.

\- `scripts/validation/verify\_install.py` - Verifies that the required Python packages are installed correctly.

\- `scripts/simulation/run\_random\_robot.py` - Runs the Fetch robot using random actions.

\- `scripts/simulation/run\_scripted\_robot.py` - Runs controlled robot movements and records trajectory data.

\- `docs/concepts.md` - Records definitions and explanations of important robotics concepts.

\- `docs/weekly-notes/week01.md` - Contains my notes and progress from Week 1.

\- `notebooks/01\_environment.ipynb` - Analyzes and plots the recorded end-effector trajectory.

\- `data/processed/trajectory.csv` - Stores the recorded step, time, and XYZ end-effector positions from the experiment.

