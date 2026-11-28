# Solving and Predicting the Dynamics of Coupled Pendulums Using Artificial Neural Networks

**Course:** MTH 717\
**Author:** Guguloth Lokesh\
**Roll Number:** 230426

## Project Overview

This project studies the dynamics of two spring-coupled pendulums using
a numerical ODE solver and a Physics-Informed Neural Network (PINN). The
coupled equations of motion are solved using SciPy's adaptive
Runge--Kutta method (RK45). A PINN is then trained to approximate the
angular positions of both pendulums as functions of time while
satisfying the governing differential equations and initial conditions.

The two approaches are compared using plots of angular displacement and
absolute error, together with Mean Absolute Error (MAE).

## Objectives

-   Solve the coupled pendulum equations using RK45.
-   Build a PINN that takes time as input and predicts the angles of
    both pendulums.
-   Study undamped, underdamped, and overdamped motion.
-   Compare PINN predictions against RK45 reference solutions.
-   Examine symmetric and antisymmetric initial conditions.
-   Evaluate prediction accuracy using absolute error and MAE.

## Physical Model

For small angular displacements, the equations used in the project are:

\[ `\ddot{\theta}`{=tex}\_1 =
-`\frac{g}{L}`{=tex}`\theta`{=tex}\_1-`\frac{\gamma}{m}`{=tex}`\dot{\theta}`{=tex}\_1-`\frac{k}{m}`{=tex}(`\theta`{=tex}\_1-`\theta`{=tex}\_2)
\]

\[ `\ddot{\theta}`{=tex}\_2 =
-`\frac{g}{L}`{=tex}`\theta`{=tex}\_2-`\frac{\gamma}{m}`{=tex}`\dot{\theta}`{=tex}\_2-`\frac{k}{m}`{=tex}(`\theta`{=tex}\_2-`\theta`{=tex}\_1)
\]

where (`\theta`{=tex}\_1,`\theta`{=tex}\_2) are the angular
displacements, (g) is gravitational acceleration, (L) is pendulum
length, (m) is bob mass, (k) is the coupling spring constant, and
(`\gamma`{=tex}) is the damping coefficient.

### Parameters

  Parameter                                Symbol       Value
  ---------------------------- ------------------ -----------
  Gravitational acceleration                \(g\)   9.81 m/s²
  Pendulum length                           \(L\)       1.0 m
  Bob mass                                  \(m\)      1.0 kg
  Spring constant                           \(k\)     2.0 N/m
  No damping                     (`\gamma`{=tex})    0.0 kg/s
  Underdamping                   (`\gamma`{=tex})    0.5 kg/s
  Overdamping                    (`\gamma`{=tex})    5.0 kg/s

## Cases Studied

Three damping regimes are considered:

  Regime          Damping coefficient Expected behaviour
  ------------- --------------------- --------------------------------------------
  Undamped                        0.0 Sustained oscillations
  Underdamped                     0.5 Oscillations with decreasing amplitude
  Overdamped                      5.0 Non-oscillatory return towards equilibrium

For each regime, two sets of initial conditions are studied:

-   **Symmetric:** (`\theta`{=tex}\_1(0)=0.6),
    (`\theta`{=tex}\_2(0)=0.6), and both initial angular velocities are
    zero.
-   **Antisymmetric:** (`\theta`{=tex}\_1(0)=0.6),
    (`\theta`{=tex}\_2(0)=-0.6), and both initial angular velocities are
    zero.

This gives six combinations of damping regime and initial condition.

## Methodology

### 1. RK45 Numerical Solution

The second-order equations are rewritten as a first-order system with
four state variables: the two angular positions and their angular
velocities. The system is solved using `scipy.integrate.solve_ivp` with
`method='RK45'`.

-   Simulation interval: 0 to 15 seconds
-   Number of evaluation points: 1000
-   RK45 solutions are used as the reference for comparison.

### 2. Physics-Informed Neural Network

A separate PINN is trained for each damping and initial-condition
combination.

**Network architecture**

-   Input: time (t) (one scalar)
-   Hidden layer 1: 64 neurons, `tanh` activation
-   Hidden layer 2: 64 neurons, `tanh` activation
-   Output: two angular predictions, (`\theta`{=tex}\_1(t)) and
    (`\theta`{=tex}\_2(t))
-   Trainable parameters: 4,418
-   Weight initialization: Glorot Normal

The `tanh` activation is smooth and differentiable, allowing the time
derivatives required by the physics-based loss to be computed using
TensorFlow automatic differentiation.

**Training configuration**

  Setting                                     Value
  ------------------------------- -----------------
  Optimizer                                    Adam
  Learning rate                               0.005
  Epochs                                       2000
  Training time interval            0 to 10 seconds
  Collocation points                            400
  Initial-condition loss weight                 100

The total loss combines the ODE residual loss and the initial-condition
loss:

\[
`\mathcal{L}`{=tex}*{total}=`\mathcal{L}`{=tex}*{ODE}+100`\mathcal{L}`{=tex}\_{IC}
\]

The ODE residual penalizes violations of the coupled equations. The
initial-condition term ensures that the predicted initial angles and
angular velocities match the selected case.

## Evaluation

PINN predictions are compared with RK45 values at matching time points.
The project calculates the pointwise absolute error and Mean Absolute
Error:

\[
MAE=`\frac{1}{N}`{=tex}`\sum`{=tex}*{j=1}\^{N}`\left`{=tex}\|`\hat{\theta}`{=tex}(t_j)-`\theta`{=tex}*{RK45}(t_j)`\right`{=tex}\|
\]

MAE is measured in radians. The notebook also generates plots comparing
RK45 and PINN angular trajectories and plots showing the prediction
errors.

## Results Summary

The project report finds that:

-   The RK45 solver produces smooth numerical solutions for all six
    cases.
-   The PINN captures the main oscillatory and decaying behaviours.
-   The undamped and overdamped cases are generally learned more
    accurately than the underdamped cases.
-   The underdamped cases can show phase errors, particularly at later
    times.
-   The antisymmetric relationship between the two pendulums is learned
    by the PINN from the equations and initial conditions.

The report gives approximate MAE ranges of (10\^{-3}) to (10\^{-2})
radians across the cases. Exact values may vary with neural-network
initialization and training.

## Repository Contents

  -------------------------------------------------------------------------------
  File                                        Description
  ------------------------------------------- -----------------------------------
  `GLokesh_230426_MTH717Project code.ipynb`   Jupyter Notebook containing the
                                              RK45 solver, PINN implementation,
                                              training, plots, and error analysis

  `Lokesh_230426_MTH717-Project Report.pdf`   Project report describing the
                                              model, methodology, results, and
                                              conclusions

  `README.md`                                 Project overview and instructions
  -------------------------------------------------------------------------------

## Requirements

The notebook uses Python and the following libraries:

-   NumPy
-   TensorFlow
-   Matplotlib
-   SciPy
-   Jupyter Notebook or JupyterLab

Install the dependencies with:

``` bash
pip install numpy tensorflow matplotlib scipy jupyter
```

## How to Run

1.  Clone or download this repository.

2.  Install the required dependencies.

3.  Open the notebook:

    ``` bash
    jupyter notebook "GLokesh_230426_MTH717Project code.ipynb"
    ```

4.  Run the notebook cells in order, from top to bottom.

5.  Review the RK45 solutions, PINN training output, comparison plots,
    and error analysis.

## Limitations and Future Improvements

The PINN is trained over the interval 0--10 seconds, whereas the RK45
reference simulation is evaluated over 0--15 seconds. Predictions
plotted beyond the PINN training interval therefore involve
extrapolation and should be interpreted with care. The current
implementation also trains separate models for each case.

Possible improvements include training a single PINN that accepts both
time and damping coefficient as inputs, improving the loss balancing and
sampling strategy, and extending the model to more complex pendulum
systems.

## Conclusion

This project demonstrates how a classical numerical solver and a
physics-informed learning approach can be used to study a coupled
pendulum system. RK45 provides the numerical reference, while the PINN
learns an approximation constrained by the governing physical equations
and initial conditions. Their comparison highlights the accuracy and
speed of numerical integration as well as the potential and limitations
of PINNs for learning dynamical systems.
