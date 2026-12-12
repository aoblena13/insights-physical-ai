import pandas as pd
import matplotlib.pyplot as plt

from src.reconstruction.finite_difference import finite_difference
from src.reconstruction.filtering import moving_average, savitzky_golay


# ============================================================
# 1. LOAD GROUND-TRUTH DATA
# ============================================================

data = pd.read_csv("data/raw/EXP-001/ground_truth.csv")


# ============================================================
# 2. EXTRACT SIMULATOR DATA
# ============================================================

# Gripper position
x_positions = data["gripper_x"]
y_positions = data["gripper_y"]
z_positions = data["gripper_z"]

# Simulator velocity
vx_sim = data["gripper_vx_sim"]
vy_sim = data["gripper_vy_sim"]
vz_sim = data["gripper_vz_sim"]

# Convert simulator velocity values to m/s
vx_sim_scaled = vx_sim / 0.04
vy_sim_scaled = vy_sim / 0.04
vz_sim_scaled = vz_sim / 0.04

# Time arrays
time = data["simulation_time"].iloc[1:].to_numpy()
accel_time = data["simulation_time"].iloc[2:].to_numpy()


# ============================================================
# 3. RECONSTRUCT VELOCITY FROM POSITION
# ============================================================

vx = finite_difference(x_positions, 0.04)
vy = finite_difference(y_positions, 0.04)
vz = finite_difference(z_positions, 0.04)


# ============================================================
# 4. FILTER RECONSTRUCTED VELOCITY
# ============================================================

# Moving average
vx_ma = moving_average(vx, 5)
time_ma = time[2:-2]

# Savitzky-Golay
vx_sg = savitzky_golay(vx, 5, 2)


# ============================================================
# 5. VELOCITY ERROR
# ============================================================

# Align simulator velocity with reconstructed velocity
vx_sim_compare = vx_sim_scaled.iloc[1:].to_numpy()

# Use the same 45 timestamps for fair comparison
vx_raw_compare = vx[2:-2]
vx_sg_compare = vx_sg[2:-2]
vx_sim_ma = vx_sim_compare[2:-2]

# Calculate MAE
raw_velocity_mae = abs(vx_raw_compare - vx_sim_ma).mean()
ma_velocity_mae = abs(vx_ma - vx_sim_ma).mean()
sg_velocity_mae = abs(vx_sg_compare - vx_sim_ma).mean()


# ============================================================
# 6. RECONSTRUCT ACCELERATION FROM VELOCITY
# ============================================================

ax = finite_difference(vx, 0.04)
ay = finite_difference(vy, 0.04)
az = finite_difference(vz, 0.04)


# ============================================================
# 7. FILTER RECONSTRUCTED ACCELERATION
# ============================================================

# Moving average
ax_ma = moving_average(ax, 5)
accel_time_ma = accel_time[2:-2]

# Savitzky-Golay
ax_sg = savitzky_golay(ax, 5, 2)


# ============================================================
# 8. ACCELERATION REFERENCE AND ERROR
# ============================================================

# Calculate reference acceleration from simulator velocity
ax_sim = finite_difference(vx_sim_compare, 0.04)

# Use the same 44 timestamps for fair comparison
ax_raw_compare = ax[2:-2]
ax_sg_compare = ax_sg[2:-2]
ax_sim_compare = ax_sim[2:-2]

# Calculate MAE
raw_accel_mae = abs(ax_raw_compare - ax_sim_compare).mean()
ma_accel_mae = abs(ax_ma - ax_sim_compare).mean()
sg_accel_mae = abs(ax_sg_compare - ax_sim_compare).mean()


# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("Velocity MAE")
print("Raw:", raw_velocity_mae)
print("Moving Average:", ma_velocity_mae)
print("Savitzky-Golay:", sg_velocity_mae)

print("\nAcceleration MAE")
print("Raw:", raw_accel_mae)
print("Moving Average:", ma_accel_mae)
print("Savitzky-Golay:", sg_accel_mae)


# ============================================================
# 10. VELOCITY PLOT
# ============================================================

plt.figure()

plt.plot(time, vx, label="Raw Finite Difference")
plt.plot(time_ma, vx_ma, label="Moving Average")
plt.plot(time, vx_sg, label="Savitzky-Golay")
plt.plot(time, vx_sim_compare, label="Simulator Reference")

plt.xlabel("Time (s)")
plt.ylabel("X Velocity (m/s)")
plt.title("Gripper X Velocity: Raw, Filtered, and Simulator Reference")
plt.legend()
plt.grid()

plt.savefig("results/velocity_comparison.png")


# ============================================================
# 11. POSITION PLOT
# ============================================================

plt.figure()

plt.plot(data["simulation_time"], x_positions)

plt.xlabel("Time (s)")
plt.ylabel("X Position (m)")
plt.title("Gripper X Position")
plt.grid()

plt.savefig("results/x_position.png")


# ============================================================
# 12. ACCELERATION PLOT
# ============================================================

plt.figure()

plt.plot(accel_time, ax, label="Raw Finite Difference")
plt.plot(accel_time_ma, ax_ma, label="Moving Average")
plt.plot(accel_time, ax_sg, label="Savitzky-Golay")
plt.plot(accel_time, ax_sim, label="Simulator-Derived Reference")

plt.xlabel("Time (s)")
plt.ylabel("X Acceleration (m/s^2)")
plt.title("Gripper X Acceleration: Raw vs Filtered")
plt.legend()
plt.grid()

plt.savefig("results/x_acceleration.png")

plt.show()