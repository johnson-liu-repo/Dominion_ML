<div align="justify">

<p align="center">
———Work in progress———
</p>

# Deep Q-Learning for Dominion

<div align="center">

<!-- [![Screenshot of the Q-Learning Grid World Visualizer, showing a trained agent's Q-values on a grid alongside a live Bellman update panel](docs/images/q-learning-visualizer.png)](https://johnson-liu-repo.github.io/Dominion_ML/q-learning-visualizer/)

### ▶ [(this doesn't work yet) Open the interactive Q-Learning Visualizer](https://johnson-liu-repo.github.io/Dominion_ML/q-learning-visualizer/) -->

<!-- *Runs entirely in your browser. Train a tabular Q-learner or a Deep Q-Network on a grid world,<br>step through individual Bellman updates, and watch value propagate back from the goal.* -->

</div>

By Johnson Liu\
liujohnson.jl@gmail.com\
[https://github.com/johnson-liu-repo/Dominion_ML](https://github.com/johnson-liu-repo/Dominion_ML)

Reinforcement learning model built on top of Evanofslack's Dominion engine, Pyminion:\
[https://github.com/evanofslack/pyminion](https://github.com/evanofslack/pyminion).

---

> ~ Add blurp here ~

### Contents
<a id="contents"></a>
1. [Reinforcement Learning](#reinforcement-learning)\
  1.1 [Sequential Decision Making](#sequential-decision-making)\
  1.2 [Markov Decision Processes](#markov-decision-processes)\
  1.3 [Policies, Returns, and Value Functions](#policies-returns-and-value-functions)\
  1.4 [Bellman Equations](#bellman-equations)\
  1.5 [Temporal-Difference Learning](#temporal-difference-learning)

2. [Q-Learning](#q-learning)\
  2.1 [The Q-Learning Update](#the-q-learning-update)\
  2.2 [Behavior and Target Policies](#behavior-and-target-policies)\
  2.3 [Exploration and ϵ-Greedy Action Selection](#exploration-and-ϵ-greedy-action-selection)\
  2.4 [Tabular Q-Learning](#tabular-q-learning)\
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.4.1 [Example of Tabular Q-Learning in a Simple Deckbuilder](#example-of-tabular-q-learning-in-a-simple-deckbuilder)\
  2.5 [Strengths and Limitations of Tabular Q-Learning](#strengths-and-limitations-of-tabular-q-learning)

3. [Deep Q-Learning](#deep-q-learning)\
  3.1 [From Tables to Function Approximation](#from-tables-to-function-approximation)\
  3.2 [Neural Networks](#neural-networks)\
  3.3 [Approximating Action Values](#approximating-action-values)\
  3.4 [The Deep Q-Network](#the-deep-q-network)\
  3.5 [Experience Replay](#experience-replay)\
  3.6 [Target Networks](#target-networks)\
  3.7 [Double DQN](#double-dqn)\
  3.8 [Dueling DQN](#dueling-dqn)\
  3.9 [Legal-Action Masking](#legal-action-masking)

<!-- 4. [Deep Q-Learning for Dominion](#deep-q-learning-for-dominion)\
  4.1 [Why Dominion Is a Reinforcement-Learning Problem](#why-dominion-is-a-reinforcement-learning-problem)\
  4.2 [Dominion as a Markov Decision Process](#dominion-as-a-markov-decision-process)\
  4.3 [State Representation](#state-representation)\
  4.4 [Action Representation](#action-representation)\
  4.5 [Reward Design](#reward-design)\
  4.6 [Opponent Policies](#opponent-policies)\
  4.7 [Curriculum Learning](#curriculum-learning)\
  4.8 [Agent Architecture](#agent-architecture)\
  4.9 [Training Procedure](#training-procedure)\
  4.10 [Evaluation](#evaluation)\
  4.11 [Current Limitations and Future Work](#current-limitations-and-future-work) -->


<a id="reinforcement-learning"></a>
## 1. Reinforcement Learning

For simple games with small state spaces, optimal strategies can be found through game-theoretic models and exact dynamic programming.
However, for games with an enormous number of states, deriving such strategies using these analytical and algorithmic optimization methods becomes computationally intractable.
Reinforcement learning seeks to approximate complex strategies by framing the game as a Markov Decision Process, where an agent uses its iterative, experiential interaction with the environment to learn near-optimal policies without having to map out the entire state space.
Instead, the agent learns by trial and error, guided by a scalar reward signal that it seeks to maximize over discrete time steps.

<a id="sequential-decision-making"></a>
### 1.1 Sequential Decision Making

Given states $S_t$ at time $t$, future states $S_{t+1}$, the rewards $R_t$ for state transitions, and the actions $A_t$ that map $S_t$ into $S_{t+1}$, the reinforcement agent seeks to maximize its return

$$
\begin{aligned}
G_t &= R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \ldots \\
G_t &= \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}
\end{aligned}
$$

where $\gamma \in [0,1]$ is a discount factor for future returns.


> ... more writing here ...


<a id="markov-decision-processes"></a>
### 1.2 Markov Decision Processes

A Markov decision process (MDP) is a 4-tuple defined as

$$
(𝒮, 𝒜, 𝒫, ℛ)
$$

where $𝒮$ is the state space, $𝒜$ is the action space, $𝒫 = P(s' \mid s, a)$ is the probability of transitioning from state $s$ to $s'$ through action $a$, and $ℛ(s,a,s')$ is the reward for the transition from state $s$ to $s'$ through action $a$.
Generally the reward is written as

$$
r(s,a,s') = 𝔼\left[ R_{t+1} \mid S_t = s, A_t = a, S_{t+1} = s' \right]
$$

MDPs have the property where the probability of an event happening in the present $(s, a)$ is independent of the process's history:

$$
P \big( S_{t+1} \mid S_t, A_t \big) = P \big( S_{t+1} \mid S_t, A_t, S_{t-1}, A_{t-1}, \ldots \big) \ .
$$

<a id="policies-returns-and-value-functions"></a>
### 1.3 Policies, Returns, and Value Functions

Following a deterministic policy, the agent's behavior is defined by

$$
a = \pi(s) \in 𝒜
$$

where $\pi(s)$ is a policy mapping each state $s$ to an action $a$.
Acting on a deterministic policy, the agent picks a single, specific action for each state, regardless of the value of that action.
A greedy policy is specifically one in which the agent picks the action that yields the highest expected return.
A stochastic policy $\pi(𝒜 \mid 𝒮)$ maps states to probability distributions over actions.
Given state $s$, the agent picks action $a$ with probability $\pi(a \mid s)$.

The state-value function

<b id="eq-quadratic"></b>

$$
V^\pi(s) = 𝔼\left[ G_t \mid S_t = s \right]  \qquad \text{(1)} \%\%\ MAGIT_PARSER_PROTECT%%
$$

gives the expected return for the agent if it starts in state $s$ and follows policy $\pi$ in all future steps.
The state-action value function

$$
Q^\pi(s,a) = 𝔼\left[ G_t \mid S_t = s, A_t = a\right ]
$$

gives the expected return for the agent if it starts in state $s$ and follows action $a$ and then policy $\pi$ forwards.
The optimal policy is one in which the action-value function is maximized:

$$
\pi_\*(s) \in \mathop{\rm argmax}_{a} \ q_\*(s,a)
$$

<a id="bellman-equations"></a>
### 1.4 Bellman Equations
The Bellman Expectation Equations are recursive equations used for policy evaluation of fixed policies.
Starting with the [state-value equation](#policies-returns-and-value-functions) and substituting in the definition of $G_t$, we have

$$
V^\pi(s) = 𝔼\left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \;\middle|\; S_t = s \right] \ .
$$

Separating the first term from the rest of the summation, factoring out a $\gamma$ from the remaining sum, and reindexing, we have

$$
V^\pi(s) = 𝔼\left[ \gamma^0 R_{t+1} + \gamma \sum_{k=0}^{\infty} \gamma^k R_{t+k+2} \;\middle|\; S_t = s\right ] \ .
$$

And applying linearity of expectation, this becomes

$$
V^\pi(s) = 𝔼\left[ \gamma^0 R_{t+1} \;\middle|\; S_t = s \right] + \gamma 𝔼\left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k+2} \;\middle|\; S_t = s \right]
$$

$$
V^\pi(s) = 𝔼\left[ R_{t+1} \;\middle|\; S_t = s \right] + \gamma 𝔼\left[ G_{t+1} \;\middle|\; S_t = s \right] \ .
$$

This equation says that the value of the current state under policy $\pi$ is the sum of the expected immediate reward of transitioning from state $s$ to $s'$ and the discounted expected future return $G_{t+1}$ starting from the next time step.
The expected immediate reward for being in the current state is computed as the summation over all possible actions and all possible successor states while multiplying together the probability that the agent will take action $a$ ( $\pi(a|s)$ ) while in state $s$, the probability that the environment will transistion to state $s'$ ( $P(s' | s, a)$ ), and the reward for transitioning to state $s'$ through action $a$ ( $r(s, a, s')$ ):

$$
𝔼\left[ R_{t+1} \;\middle|\; S_t = s \right] = \sum_{a \in 𝒜} \pi(a | s) \sum_{s' \in 𝒮} P(s' | s, a) r(s, a, s') \ .
$$

The expected future return for being in state $s$ is found through summing over all actions and all states $s'$ and multiplying $\pi(a | s)$, $P(s' | s, a)$, and the state-value of the next state ( $V^\pi (s')$ ):

$$
𝔼\left[ G_{t+1} \;\middle|\; S_t = s \right] = \sum_{a \in 𝒜} \pi(a | s) \sum_{s' \in 𝒮} P(s' | s, a) V^\pi(s') \ .
$$

Put together, we have

$$
V^\pi(s) = \sum_{a \in 𝒜} \left( \pi(a | s) \sum_{s' \in 𝒮} \bigg( P(s' | s, a) \Big( r(s,a,s') + \gamma V^\pi(s') \Big) \bigg) \right) \ .
$$

The Q-value of a state-action pair is defined as the reward received for taking action $a$ in state $s$ plus the discounted expected value of being in the new state:

$$
Q(s, a) = r(s, a) + \gamma \sum_{s' \in 𝒮} P(s' | s, a) V^\pi (s') \ . \qquad \text{(2)} \%\%\ MAGIT_PARSER_PROTECT%%
$$

If the agent follows an optimal policy $\pi^*$, then the value of being in some state is equal to the return that the agent gets from taking the optimal action within that state corresponding to the largest possible Q-value out of all of the agent's options:

$$
V^\*(s) = \max_{a} Q^\*(s,a) \ .
$$

The [state-action value equation](#bellman-equations) is then

$$
Q^\*(s, a) = r(s, a) + \gamma \sum_{s' \in 𝒮} P(s' | s, a) \max_{a'} Q^\*(s',a') \ .
$$

Although the agent is taking its best possible action, there is some uncertainty in the state transition within the environment, expressed in the summation over $P(s' | s, a)$.

<a id="temporal-difference-learning"></a>
### 1.5 Temporal-Difference Learning

Because the agent does not know the probabilities of the state transitions from state s, V(s) cannot be directly computed.
Instead, temporal-difference learning allows the agent to learn from sampled transitions and bootstrap from existing value estimates to iteratively update the state-values.
After initializing the V-values (usually to 0), the agent repeatedly samples the environment to make updates to the estimation of $V(S_t)$.
Starting from some state and acting through policy $\pi$, the agent will visit the possible next states with frequencies that match the actual next state probability distribution.
Over many iterations, this sampling takes the place of the summation over transition probabilities through averaging over many outcomes.

Given the current state and the agent's chosen successor state, the state-value function $V(s)$ for the current state is computed using the transition reward and state-value of the next state:

$$
V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right] \ .
$$

This is the general temporal-difference update for the state-value function, where $\alpha$ is the learning rate and $R_{t+1} + \gamma V(S_{t+1})$ is the target for the update.

[Return to Table of Contents](#contents)

---

<a id="q-learning"></a>
## 2. Q-Learning

While temporal-difference prediction is used by an agent to evaluate a fixed policy based on the actions that it has already chosen, Q-learning is a control algorithm that allows the agent to search for the best actions to define an optimal policy.
Q-learning adapts the empirical sampling and bootstrapping mechanisms from temporal-difference updates to compute the state-action value function $Q(s,a)$ instead of the state-value function $V(s)$.
This gives the agent a way to find actions that lead to the greatest future return through the use of the $\max$ operator to differentiate between different future states with different state-values.

Typically, the agent does not know the environment's probability distribution for next state transitions.
Rather than summing over all possible actions allowed within the current state to compute the expected return, the agent uses the current value of $Q(s,a)$ and some policy, such as $\epsilon$-greedy, to decide how to act.
The agent then observes the immediate reward for its action and the value of the new state to compute a target value, updating the Q-value of the state-action pair that led to the transition

Once the stored Q-values for each state-action pair are optimized, the agent can form its behavior by using these values to choose an action in a given state (e.g. acting greedily by choosing the action with the largest Q-value).
The formal greedy policy is defined as

$$
\pi(s) = \arg\max_{a \in \mathcal{A}(s)} Q(s,a) \ .
$$

<a id="the-q-learning-update"></a>
### 2.1 The Q-Learning Update

To iteratively approximate the optimal action-value function, the Q-learning algorithm uses temporal-difference bootstrapping to update its estimates.
Adapting the formula for computing $Q(S,A)$ to use in temporal-difference updates, we have

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \left[ R_{t+1} + \gamma\max_{a'}Q(S_{t+1},a') - Q(S_t,A_t) \right]
$$

or

$$
Q(S_t,A_t) \leftarrow (1 - \alpha)Q(S_t,A_t) + \alpha\left[ R_{t+1} + \gamma\max_{a'}Q(S_{t+1},a') \right] \ .
$$

$Q(S_t,A_t)$ is the current estimate for the state-action value for state $S_t$ and action $A_t$.
The temporal-difference (TD) target $R_{t+1} + \gamma\max_{a'}Q(S_{t+1},a')$ represents the discounted local estimate of the total return.
It is the sum of the immediate scalar reward $R_{t+1}$ for taking a specific action in the current state and the discounted maximum expected value available in the successor state $S_{t+1}$.
The TD error is the difference between this lookahead target and the current estimate.
The parameter $\alpha \in (0, 1]$ represents the learning rate, which scales the TD error before it is added to the current Q-value.
After being scaled by the learning rate, the change in the Q-value is added to the current Q-value, with the result replacing the old value.
Through the second equation, the update can be seen as a weighted average (or convex combination) of the historical estimate and the newly observed TD target.

Assuming that all state-action pairs are visited infinitely often and the learning rate satisfies the Robbins–Monro conditions, the estimated Q-values are guaranteed to converge onto the unique optimal action-value function $Q^∗(s,a)$, which satisfies the Bellman optimality equation.

The Robbins-Monro conditions require that the learning rate (step size) $\alpha$ satisfies the following two conditions:
1. The sum of the learning rates diverges.\
\
This condition ensures that learning rates are initially large enough to allow the agent to escape arbitrary initial conditions and explore the state space without getting stuck in localized regions.

$$
\lim_{N \to \infty} \sum_{t=0}^{N} \alpha_t = \infty
$$

2. The sum of the squares of the learning rates converges.\
\
This condition makes sure that the learning rates are eventually small enough to allow the agent to converge to a stable solution without oscillating around the optimal value.

$$
\lim_{N \to \infty} \sum_{t=0}^{N} \alpha_t^2 < \infty
$$


<a id="behavior-and-target-policies"></a>
### 2.2 Behavior and Target Policies

Q-learning is classified as an off-policy algorithm because the strategy the agent follows to collect data is completely decoupled from the strategy it is trying to optimize. This separation is what enables the fundamental exploration-exploitation trade-off during training. The agent's exploratory behavior policy (such as ϵ-greedy action selection) is used to interact with the environment and gather diverse transition data, even through suboptimal actions. Meanwhile, the target policy—the strategy the agent is actively optimizing to maximize long-term cumulative return—is a purely greedy policy derived from the learned Q-values:

$$
\pi(s) = \arg\max_{a \in \mathcal{A}(s)} Q(s,a)
$$

Once the agent has chosen an action in the current state, it updates $Q(S_t, A_t)$ using the highest Q-value from the next state as part of the target.
This state-action value is $\max_{a'} Q(S_{t+1}, a')$ corresponding to the action that gives the highest expected return out of all possible actions available in that new state.
Once $Q(S_t, A_t)$ is updated, rather than following the target policy and actually taking the action $a = \text{argmax}_{a'}Q(S_{t+1},a')$, the agent is free to follow its behavior policy to determine its next physical move.
This is why the update mechanism in Q-learning is classified as off-policy.

SARSA, an "on-policy" algorithm, stands for "State, Action, Reward, State, Action".
Instead of decoupling the behavior and target policies like in Q-learning, SARSA uses the actual next action $A_{t+1}$ in the new state $S_{t+1}$ to update $Q(S_t, A_t)$.
In particular, the update is

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right] \ .
$$

SARSA is called "on-policy" because the behavior policy and the target policy are the same.
The Q-value update uses the actual next action $A_{t+1}$ chosen by the active behavior policy.
In practice, SARSA is more susceptible to allowing "poor" actions to negatively affect the recursive Q-value propagation because exploratory "noise" is funneled directly into the SARSA updates.
On the other hand, because it uses the best estimated future return, Q-learning allows the agent to make "mistakes" while interacting with the environment through exploratory plays (which can possibly be suboptimal, yielding poor results) without negatively affecting the Q-value estimates in the optimal target policy.


<a id="exploration-and-ϵ-greedy-action-selection"></a>
### 2.3 Exploration and ϵ-Greedy Action Selection

The agent uses a model-free algorithm, meaning it does not have an internal model of the environment's dynamics (the transition probabilities $P(s'|s,a)$ and reward function $R(s,a)$ for every given state-action pair).
Instead of explicitly learning the entirety of the environment's dynamics, it must learn its target policy by estimating state-action values through empirical sampling (trial and error).
The agent's ultimate goal is to find a target policy that, when deterministically followed, maximizes its total return.
But since the agent lacks a model to look ahead to find the optimal action path, it must randomly sample different actions to discover which trajectories yield the best empirical results.
The agent's action $A_t$ at time $t$ is defined as

$$
A_t =
\begin{cases}
	a \in \mathcal{A}(S_t), & \epsilon \\
	\arg\max_{a \in \mathcal{A}(S_t)} Q(S_t,a), & 1-\epsilon
\end{cases}
$$

where the agent chooses uniformly from all possible valid actions given the current state $S_t$ with probability ϵ and greedily chooses the action that gives the highest state-action value with probability 1-ϵ.

During training, the training model implements epsilon (ϵ) decay.
At the beginning, all of the Q-values are uniform or randomized, making exploitation ineffective in helping the agent learn optimal actions.
Enough exploration is needed in order for the agent to begin finding "good" actions for different situations.
As the training progresses, some actions become more optimal than others and ϵ decreases so that the agent can start taking advantage of actions with high Q-values.

Near the very start of the agent's training, when states are highly symmetric, or if many states otherwise share the same maximum state-action values, the agent may encounter cases in which it must decide between multiple actions.
With the agent's epsilon-greedy policy, when it decides to act greedily, there may be multiple actions that share the maximum Q-value.
The agent must choose uniformly from tied actions in order to adequately explore different strategies and avoid becoming biased towards some that may be suboptimal.

The agent's actions during both exploration and exploitation are restricted to only the actions that are valid within the current state so that the agent does not have to learn about impossible moves.
This legal-action masking saves computational power since the agent does not have to spend time trying to execute impossible state transitions that it will never be able to select once training is complete.


<a id="tabular-q-learning"></a>
### 2.4 Tabular Q-Learning

In tabular Q-learning, the Q-values for every possible state-action pair are stored in a lookup table.
Each row $r_i$ in the table corresponds to a specific state of the environment and each column $c_j$ represents a different action.
Each non-empty entry $Q_{ij}$ in the table holds the current running (rather than static) estimate of the Q-value (expected future return) for the state-action pair $(s_i, a_j)$.
When the agent decides to exploit the environment from its current state $s$, it reads the Q-table and chooses the action $a$ that has the largest Q-value for that state's row.
Otherwise, the agent explores, randomly sampling from among all valid actions within that state.
Once an action is executed, the agent transitions to a new state and observes the environment.
It receives its immediate reward, retrieves the current Q(s,a) value and the highest possible Q-value of the next state, computes the target value and new Q-value using the [temporal-difference formula](#temporal-difference-learning).
Since Q-learning is a Temporal-Difference method, the Q-table is immediately updated with this new Q-value.
The episode then continues on to the next step, continually updating the Q-table in this bootstrapped manner.

Since the update is made to a specific cell (representing a single state-action pair), that update offers no generalization to other states, inlcuding ones that might be very similar to the state for the updated cell.
The agent learns nothing about similar or neighboring states unless it directly visits those states.
Consequently, this explicit lookup approach is only practical for environments with sufficiently small, discrete state and action spaces.

#### The Tabular Q-Learning Algorithm

The description above can be tightened into a concrete learning procedure.
[Table (1)](#tabular-q-learning-loop) lists the parts of that procedure and what each one is responsible for.

<a id="tabular-q-learning-loop"></a>
<div align="center"><b>Table 1:</b> Anatomy of the Tabular Q-Learning Loop</div>

<div align="center">

|Part|What it does|
| :---: | :--- |
|**Initialization**|Initialize $Q(s,a)$, usually to $0$, for all valid state-action pairs.|
|**Episode loop**|Reset the environment and obtain the initial state $s$.|
|**Action selection**|Choose $a$ from $s$ using the behavior policy, typically [$ϵ$-greedy](#exploration-and-ϵ-greedy-action-selection) with respect to $Q$.|
|**Environment transition**|Execute $a$, then observe the reward $r$, the next state $s'$, and whether the episode terminated.|
|**Q-learning target**|For nonterminal $s'$, compute $r + \gamma \max_{a'} Q(s',a')$. For a terminal transition, the target is just $r$.|
|**Update**|Apply $Q(s,a) \leftarrow Q(s,a) + \alpha \left[ \text{target} - Q(s,a) \right]$.|
|**Advance state**|Set $s \leftarrow s'$ and continue until termination.|
|**Repeat**|Train over many episodes, optionally decaying $ϵ$ and/or $\alpha$.|
</div>

Written out as pseudocode, the loop is:

```text
Initialize Q(s, a) = 0 for all valid state-action pairs

for each episode:
    initialize state s

    while s is not terminal:
        choose action a using epsilon-greedy policy from Q(s, ·)
        take action a
        observe reward r and next state s'

        if s' is terminal:
            target = r
        else:
            target = r + gamma * max Q(s', a') over valid actions a'

        Q(s, a) = Q(s, a) + alpha * (target - Q(s, a))

        s = s'
```

Two lines in the inner loop carry the [behavior/target policy](#behavior-and-target-policies) split described earlier.
The line that chooses the action is the **behavior policy**, and it is allowed to explore through $ϵ$-greedy selection.
The line that computes the target is the **target policy**, and it is greedy because the target uses $\max_{a'} Q(s',a')$ rather than the Q-value of whatever action the agent actually takes next.
The agent therefore learns the value of optimal future play while still behaving suboptimally in order to gather data, which is exactly what makes Q-learning **off-policy**.

The terminal case matters in practice.
A terminal $s'$ has no future to bootstrap from, so folding in $\gamma \max_{a'} Q(s',a')$ there would attribute value to a continuation that never happens and would prevent the Q-values from ever settling.

> **This doesn't work yet**\
\
 **▶ See it run:** the [interactive visualizer](https://johnson-liu-repo.github.io/Dominion_ML/q-learning-visualizer/) implements exactly this loop on a grid world. Select **Tabular Q**, switch to **Technical** mode, and the *Model* panel shows the literal Q-table filling in one row per visited state, while the *Status* panel breaks down each update into its target, TD error, and resulting Q-value.

[Return to Table of Contents](#contents)

---

[Skip Q-Learning Example](#25-strengths-and-limitations-of-tabular-q-learning)

<a id="example-of-tabular-q-learning-in-a-simple-deckbuilder"></a>
### 2.4.1 Example of Tabular Q-Learning in a Simple Deckbuilder

This is an example of tabular Q-learning in an overly simplified deck builder.
The environment has two states (the value of the agent's hand): low (L) and high (H).
For both states, the possible actions are buying a treasure card (B) and buying s score card (S).
The rewards and transitions for each state-action pair is given in [Table (2)](#reward-and-transition-table).

<a id="reward-and-transition-table"></a>
<div align="center"><b>Table 2:</b> Reward/Transition Table for a Simple Deckbuilder</div>

<div align="center">

|State (s)|Action (a)|Reward (r)|New State (s')|
| :---: | :---: | :---: | :---: |
|L <br> (low hand value)|B <br> (buy treasure card)|0|H|
|L|S <br> (buy score card)|1|L|
|H <br> (high hand value)|B|1|H|
|H|S|3|T <br> (terminal)|
</div>

#### Reward and Transition Rationale

The states and actions in [Table (2)](#reward-and-transition-table) represent a fundamental strategic dilemma in many deckbuilding games.
There is a trade-off between growing your deck "economy" and scoring points (immediate or at the end of a phase).

---
* **Low $(L)$ Hand Value $\xrightarrow{\text{Buy (B) Treasure Card}}$ High $(H)$ Hand Value $[\textbf{Reward} \ r = 0]$:**\
\
Buying a treasure card (like Silver) does not give immediate victory points ($r = 0$). However, it permanently increases the purchasing power of your deck, transitioning your future hand value from low to high.
---
* **Low $(L)$ Hand Value $\xrightarrow{\text{Buy Score (S) Card}}$ Low $(L)$ Hand Value $[\textbf{Reward} \ r = 1]$:**\
\
Buying a cheap score card (like an Estate) yields a small immediate reward ($r = 1$). However, because score cards do not contribute to your economy and "clutter" your hand, your deck's purchasing power remains low ($L$).
---
* **High $(H)$ Hand Value $\xrightarrow{\text{Buy Treasure (B) Card}}$ High $(H)$ Hand Value $[\textbf{Reward} \ r = 1]$:**\
\
Buying more treasure when your hand value is already high yields minor immediate utility ($r = 1$) and maintains your high purchasing power $(H)$.
---
* **High $(H)$ Hand Value $\rightarrow{}$ Buy Score $(S)$ Card $\rightarrow{}$ Terminal $(T)$ State $[\textbf{Reward} \ r = 3]$:**\
\
Cashing in your high hand value to buy a premium score card (like a Province) yields a massive immediate reward ($r = 3$), but depletes your resources and concludes the game, transitioning to the terminal state $(T)$.
---

#### Agent Training

The starting Q-table is initialized with 0 for all state-action pairs.

<a id="q-table-0"></a>
<div align="center"><b>Q-Table 0</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">0</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">0</td>
  </tr>
</table>
</div>

We choose the learning rate $\alpha = 0.5$ and the discount factor $\gamma = 0.9$.
The agent in this example follows the transitions shown below, with each episode always starting in state L and ending in state T.
Each update within the episodes are labeled as <b> starting state ---(action, reward)---> ending state</b>.


1. **Episode 1**\
    1.1 [Update 1](#ep1-update1):\
    &emsp; L ---(B, r = 0)---> H\
    1.2 [Update 2](#ep1-update2):\
    &emsp; H ---(S, r = 3)---> T
2. **Episode 2**\
    2.1 [Update 3](#ep2-update3):\
    &emsp; L ---(B, r = 0)---> H\
    2.2 [Update 4](#ep2-update4):\
    &emsp; H ---(S, r = 3)---> T
3. **Episode 3**\
    3.1 [Update 5](#ep3-update5):\
    &emsp; L ---(S, r = 1)---> L\
    3.2 [Update 6](#ep3-update6):\
    &emsp; L ---(B, r = 0)---> H\
    3.3 [Update 7](#ep3-update7):\
    &emsp; H ---(S, r = 3)---> T
4. **Episode 4**\
    4.1 [Update 8](#ep4-update8):\
    &emsp; L ---(B, r = 0)---> H\
    4.2 [Update 9](#ep4-update9):\
    &emsp; H ---(B, r = 1)---> H\
    4.3 [Update 10](#ep4-update10):\
    &emsp; H ---(S, r = 3)---> T


---

<a id="ep1-update1"></a>
##### Episode 1 — Update 1 ($k=1$)
In the first update, the agent transitions from state L to state H through action B and receives reward $r = 0$.
The formula used to update $Q(\text{L,B})$ is

$$
Q_1(\text{L,B}) = (1-\alpha) Q_0(\text{L,B}) + \alpha \left[ r + \gamma \max_{a'}Q_0(\text{H}, a') \right] \ .
$$

Since there are only two possible actions when the agent is in state H, $\max_{a'}$ is just the maximum between the Q-values for the state-action pairs (H,B) and (H,S).
Therefore,

$$
Q_1(\text{L,B}) = (1-\alpha) Q_0(\text{L,B}) + \alpha \left[ r + \gamma \max_{}\left(  Q_0(\text{H,B}), Q_0(\text{H,S})\right) \right] \ .
$$

Looking at the initial Q-table, the relevant Q-values are $Q(\text{L,B}) = 0$, $Q(\text{H,B}) = 0$, and $Q(\text{H,S}) = 0$.
The equation is then

$$
Q_1(\text{L,B}) = (1-0.5) (0) + 0.5 \left[ 0 + 0.9 \max_{}\left( 0, 0\right) \right] \ .
$$

This results in $Q_1(\text{L,B}) = 0$.
The Q-table is immediately updated with this "new" value (although it is the same as the old value).

---

<a id="ep1-update2"></a>
##### Episode 1 — Update 2 ($k=2$)

For the second update, the agent transitions from state H to the terminal state L through action S and receives reward $r=3$.
The formula for this update is

$$
Q_2(\text{H,S}) = (1-\alpha) Q_1(\text{H,S}) + \alpha \left[ r + \gamma \max_{a'}Q_1(\text{T}, a') \right] \ .
$$

Since T is the terminal state, $\max_{a'}Q_1(\text{T},a')$ returns 0.
So we have

$$
Q_2(\text{H,S}) = (1-0.5) (0) + 0.5 \left[ 3 + 0.9 (0) \right] 
 ,
$$

giving $Q_2(\text{H,S}) = 1.5$ as the updated Q-value for taking action S in state H.
The Q-table is updated with this new Q-value:

<a id="q-table-after-update-2"></a>
<div align="center"><b>Q-Table After Update 2</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">0</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">0 ---> 1.5</td>
  </tr>
</table>
</div>

---

<a id="ep2-update3"></a>
##### Episode 2 — Update 3 ($k=3$)

In Episode 2, the agent will make the same transitions as in Episode 1 (transitioning from state L to state H through action B with a reward of $r=0$), but the new Q-values will be computed using the new Q-table.
The first update uses the same equation as [Episode 1 — Update 1](#ep1-update1):

$$
Q_3(\text{L,B}) = (1-\alpha) Q_2(\text{L,B}) + \alpha \left[ r + \gamma \max_{a'}Q_2(\text{H}, a') \right]
$$

$$
Q_3(\text{L,B}) = (1-\alpha) Q_2(\text{L,B}) + \alpha \left[ r + \gamma \max_{}\left(  Q_2(\text{H,B}), Q_2(\text{H,S})\right) \right] \ .
$$

But now that the Q-table has been updated during Episode 1, the specific values that we use to substitute for the variables in this equation are different from those that we used in Episode 1, Update 1.
Particularly, the difference is that $Q(\text{H,S})$ now equals 1.5 instead of 0:

$$
Q_3(\text{L,B}) = (1-0.5) (0) + 0.5 \left[ 0 + 0.9 \max_{}\left( 0, 1.5\right) \right]
$$

$$
Q_3(\text{L,B}) = 0.675 \ .
$$

Through bootstrapping, the agent sees that the (current) estimated value of taking action B while in state L is 0.675 even though the immediate reword is 0 because the agent now knows that being in state H holds future value (due to the updates made during Episode 1).

<a id="q-table-after-update-3"></a>
<div align="center"><b>Q-Table After Update 3</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">0 ---> 0.675</td>
    <td style="padding: 12px;">0</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">1.5</td>
  </tr>
</table>
</div>

---

<a id="ep2-update4"></a>
##### Episode 2 — Update 4 ($k=4$)

The second transition in Episode 2 is again the same as that in Episode 1 (from state H to T through action S with a reward of $r=3$).
The update is

$$
Q_4(\text{H,S}) = (1-\alpha) Q_3(\text{H,S}) + \alpha \left[ r + \gamma \max_{a'}Q_3(\text{T}, a') \right] \ .
$$

Again, since T is the terminal state, $\max_{a'}Q(\text{T},a')$ returns 0, and using the previously updated value for $Q(\text{H,S})$, we have

$$
Q_4(\text{H,S}) = (1-0.5) (1.5) + 0.5 \left[ 3 + 0.9 (0) \right]
$$

$$
Q_4(\text{H,S}) = 2.25 \ .
$$

<a id="q-table-after-update-4"></a>
<div align="center"><b>Q-Table After Update 4</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">0.675</td>
    <td style="padding: 12px;">0</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">1.5 ---> 2.25</td>
  </tr>
</table>
</div>

---

<a id="ep3-update5"></a>
##### Episode 3 — Update 5 ($k=5$)

In Episode 3, the agent goes through a different transition path than in Episodes 1 and 2.
The agent also takes three transitions instead of two for it to reach the end of the episode (once it reaches the terminal state).
Transitioning from state L to state L through action S with a reward of $r=1$, the Q-value update is

$$
Q_5(\text{L,S}) = (1-\alpha) Q_4(\text{L,S}) + \alpha \left[ r + \gamma \max_{a'}Q_4(\text{L}, a') \right]
$$

$$
Q_5(\text{L,S}) = (1-\alpha) Q_4(\text{L,S}) + \alpha \left[ r + \gamma \max_{}(Q_4(\text{L,B}), Q_4(\text{L,S})) \right]
$$

$$
Q_5(\text{L,S}) = (1-0.5)(0) + 0.5 \left[ 1 + 0.9(0.675) \right]
$$

$$
Q_5(\text{L,S}) = 0.80375
$$

<a id="q-table-after-update-5"></a>
<div align="center"><b>Q-Table After Update 5</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">0.675</td>
    <td style="padding: 12px;">0 ---> 0.80375</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">2.25</td>
  </tr>
</table>
</div>

---

<a id="ep3-update6"></a>
##### Episode 3 — Update 6 ($k=6$)

After its first transition in Episode 3, the agent transitions from state L to state H through action B receiving a reward of $r=0$:

$$
Q_6(\text{L,B}) = (1-\alpha) Q_5(\text{L,B}) + \alpha \left[ r + \gamma \max_{a'}Q_5(\text{H}, a') \right]
$$

$$
Q_6(\text{L,B}) = (1-\alpha) Q_5(\text{L,B}) + \alpha \left[ r + \gamma \max_{}(Q_5(\text{H,B}), Q_5(\text{H,S})) \right]
$$

$$
Q_6(\text{L,B}) = (1-0.5)(0.675) + 0.5 \left[ 0 + 0.9(2.25) \right]
$$

$$
Q_6(\text{L,B}) = 1.35
$$

<a id="q-table-after-update-6"></a>
<div align="center"><b>Q-Table After Update 6</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">0.675 ---> 1.35</td>
    <td style="padding: 12px;">0.80375</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">2.25</td>
  </tr>
</table>
</div>

---

<a id="ep3-update7"></a>
##### Episode 3 — Update 7 ($k=7$)

The final update in Episode 3 is computed using the state H to state L transition:

$$
Q_7(\text{H,S}) = (1-\alpha) Q_6(\text{H,S}) + \alpha \left[ r + \gamma \max_{a'}Q_6(\text{T}, a') \right]
$$

$$
Q_7(\text{H,S}) = (1-0.5)(2.25) + 0.5 \left[ 3 + 0.9(0) \right]
$$

$$
Q_7(\text{H,S}) = 2.625
$$

<a id="q-table-after-update-7"></a>
<div align="center"><b>Q-Table After Update 7</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">1.35</td>
    <td style="padding: 12px;">0.80375</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">2.25 ---> 2.625</td>
  </tr>
</table>
</div>

Notice that the Q-value for (H,S) is trending towards 3, the reward for taking action S in state H.
$Q(H,S) = r = 3$ is actually the target value for this state-action pair, and the Q-value is updated to be closer to this target value with each update.

---

<a id="ep4-update8"></a>
##### Episode 4 — Update 8 ($k=8$)

In the final episode, the agent first transitions from state L to H through action B with a reward of $r=0$, then remains in state H through action B with a reward of $r=1$, and finally transitions to the terminal state T through action S with a reward of $r=3$.
The first update is computed as

$$
Q_8(\text{L,B}) = (1-\alpha) Q_7(\text{L,B}) + \alpha \left[ r + \gamma \max_{a'}Q_7(\text{H}, a') \right]
$$

$$
Q_8(\text{L,B}) = (1-0.5)(1.35) + 0.5 \left[ 0 + 0.9(2.625) \right]
$$

$$
Q_8(\text{L,B}) = 1.85625
$$

<a id="q-table-after-update-8"></a>
<div align="center"><b>Q-Table After Update 8</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">1.35 ---> 1.85625</td>
    <td style="padding: 12px;">0.80375</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0</td>
    <td style="padding: 12px;">2.625</td>
  </tr>
</table>
</div>

---

<a id="ep4-update9"></a>
##### Episode 4 — Update 9 ($k=9$)

The second update in Episode 4 is computed using the state H to state H transition, and it is the first update in which the agent takes action B while in state H.
It is therefore also the first time that the entry $Q(\text{H,B})$ moves off of its initial value of 0.
Every previous update left that entry untouched simply because the agent had never sampled that particular state-action pair, which is characteristic of tabular Q-learning: an entry in the table only changes when the agent actually visits it.

This transition also returns the agent to state H rather than sending it to a new state, so the state whose Q-values are used to build the target is the same state that the agent just acted from:

$$
Q_9(\text{H,B}) = (1-\alpha) Q_8(\text{H,B}) + \alpha \left[ r + \gamma \max_{a'}Q_8(\text{H}, a') \right]
$$

$$
Q_9(\text{H,B}) = (1-\alpha) Q_8(\text{H,B}) + \alpha \left[ r + \gamma \max_{}\left( Q_8(\text{H,B}), Q_8(\text{H,S}) \right) \right] \ .
$$

Here $\max_{}\left( Q_8(\text{H,B}), Q_8(\text{H,S}) \right) = \max_{}(0, 2.625) = 2.625$, so the target is built out of the value of action S even though the agent chose action B.
This is the [off-policy](#behavior-and-target-policies) update at work: the behavior policy selected B, but the target that the agent learns towards assumes greedy play from state H onward.

$$
Q_9(\text{H,B}) = (1-0.5)(0) + 0.5 \left[ 1 + 0.9(2.625) \right]
$$

$$
Q_9(\text{H,B}) = 1.68125 \ .
$$

<a id="q-table-after-update-9"></a>
<div align="center"><b>Q-Table After Update 9</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">1.85625</td>
    <td style="padding: 12px;">0.80375</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">0 ---> 1.68125</td>
    <td style="padding: 12px;">2.625</td>
  </tr>
</table>
</div>

Even after this update, $Q(\text{H,B}) = 1.68125$ sits below $Q(\text{H,S}) = 2.625$, so S remains the greedy action in state H.
The single reward of $r=1$ that the agent collected along the way was not enough to overturn the value that (H,S) has accumulated over the previous three episodes.

---

<a id="ep4-update10"></a>
##### Episode 4 — Update 10 ($k=10$)

And finally, the last update in Episode 4 is computed using the state H to state T transition.
This is the same terminal transition that ended each of the previous episodes, so the update takes the same form that it did in [Update 2](#ep1-update2), [Update 4](#ep2-update4), and [Update 7](#ep3-update7):

$$
Q_{10}(\text{H,S}) = (1-\alpha) Q_9(\text{H,S}) + \alpha \left[ r + \gamma \max_{a'}Q_9(\text{T}, a') \right] \ .
$$

Since T is the terminal state, $\max_{a'}Q_9(\text{T},a')$ returns 0 and the discounted future term drops out entirely, leaving the immediate reward $r=3$ as the entire target:

$$
Q_{10}(\text{H,S}) = (1-0.5)(2.625) + 0.5 \left[ 3 + 0.9(0) \right]
$$

$$
Q_{10}(\text{H,S}) = 2.8125 \ .
$$

<a id="q-table-after-update-10"></a>
<div align="center"><b>Q-Table After Update 10</b>
<table style="border-collapse: collapse; width: 100%; text-align: center;">
  <tr style="border-bottom: 1px solid #ccc;">
    <td rowspan="2" style="border-right: 4px solid black; font-weight: bold; vertical-align: bottom; padding: 12px;">State (s)</td>
    <td colspan="2" style="padding: 12px;">Action (a)</td>
  </tr>
  
  <tr style="border-bottom: 4px solid black;">
    <td style="padding: 12px;">B</td>
    <td style="padding: 12px;">S</td>
  </tr>
  
  <tr style="border-bottom: 1px solid #ccc;">
    <td style="border-right: 4px solid black; padding: 12px;">L</td>
    <td style="padding: 12px;">1.85625</td>
    <td style="padding: 12px;">0.80375</td>
  </tr>

  <tr>
    <td style="border-right: 4px solid black; padding: 12px;">H</td>
    <td style="padding: 12px;">1.68125</td>
    <td style="padding: 12px;">2.625 ---> 2.8125</td>
  </tr>
</table>
</div>

This is the fourth time that the agent has taken the (H,S) transition, and the Q-value for that pair has moved through 0, 1.5, 2.25, 2.625, and now 2.8125.
Because the target for this transition is always 3 and the learning rate is fixed at $\alpha = 0.5$, each visit closes half of the remaining distance to that target, shrinking the gap from 3 to 1.5 to 0.75 to 0.375 to 0.1875.
The Q-value approaches 3 without ever quite reaching it, which is what the [temporal-difference update](#temporal-difference-learning) does when a state-action pair is sampled repeatedly with a fixed learning rate.

Reading the final Q-table greedily gives the target policy that the agent has learned over these four episodes: in state L it prefers action B (1.85625 over 0.80375), and in state H it prefers action S (2.8125 over 1.68125).
That is the path L ---(B)---> H ---(S)---> T, which is to say that the agent has learned to build up its hand with a treasure card and then cash it in for a score card.
These are still early estimates rather than converged values, however, since (H,B) has been visited only once and the agent has not yet had much opportunity to learn about it.

#### Interpretation of the Final Q-Table
The final Q-table greedily reveals the optimal target policy the agent has discovered over these four episodes:
* **In State $L$:** The agent prefers action **$B$** ($Q(\text{L, B}) = 1.85625$ vs. $Q(\text{L, S}) = 0.80375$).
* **In State $H$:** The agent prefers action **$S$** ($Q(\text{H, S}) = 2.8125$ vs. $Q(\text{H, B}) = 1.68125$).

This defines the optimal policy path: **$L \xrightarrow{B} H \xrightarrow{S} T$** (buy treasure first to build an economy, then cash in for score cards). 

This example demonstrates bootstrapping in Temporal-Difference learning.
At the start, buying treasure in state $L$ yielded a reward of $0$.
However, during Episode 1, the agent updated $Q(\text{H, S})$ to $1.5$ after receiving a terminal reward of $3$.
In Episode 2, when the agent took action $B$ from state $L$ and transitioned to $H$, the update formula "looked ahead" at the maximum value in state $H$ (which was $Q(\text{H, S}) = 1.5$).
By multiplying this future value by the discount factor $\gamma = 0.9$ and learning rate $\alpha = 0.5$, the agent propagated value backwards, raising $Q(\text{L, B})$ to $0.675$.
Over subsequent episodes, this delayed reward continued to cascade back, demonstrating that an agent can learn to value actions with zero immediate reward if they lead to lucrative future opportunities.

---

> *... Create an animation/gif for the Q-table ...*

---

<a id="strengths-and-limitations-of-tabular-q-learning"></a>
### 2.5 Strengths and Limitations of Tabular Q-Learning

#### Strengths of Tabular Q-Learning

Q-learning is model-free and off-policy.
Being model-free means that the agent does not possess, learn, or use an internal model of the environment's dynamics.
The agent does not know transition probabilities between states and the reward function for state-action pairs.
Because of this, the agent does not have an internal rule set to allow it to look ahead into future states and plan its moves.
Instead, the agent must learn expected future returns (Q-values) for state-action pairs through its direct experience within the environment.
This sampling is done through the agent's enactment of its behavior policy.
Q-learning is called off-policy because the agent's behavior policy that dictates what it does within the environment is different from the target policy that is being optimized.
This decoupling of the behavior and target policies allows the agent to build an optimal target policy while executing possibly suboptimal, highly exploratory strategies.

Unlike many other machine learning algorithms that rely on function approximation to find "optimal" Q-values, use heuristics to stabilize learning, or have no guarantee of finding global minima, the values in the Q-table in Q-learning are guaranteed to converge to the absolute, unique optimal strategy under the certain conditions.
If the agent visits every state-action pair infinitely often and if the learning rate is large enough to escape arbitrary initial conditions but eventually shrinks small enough to stabilize learning (satisfying the Robbins-Monro conditions), the Bellman optimality operator acts as a contraction mapping on the Q-table.
A contraction mapping is a function $f$ on a metric space $(M,d)$ from a set $M$ to itself with distance function $d$:

$$
\exists \ 0 \leq k < 1 \ \ ( \forall \ x,y \in M ): d(f(x),f(y)) \leq kd(x,y) \ .
$$

Let $Q_t$ be the entire Q-table (the set of Q-value estimates for all state-action pairs) at time step $t$.
The Bellman optimality operator $\mathcal{T}$ acts on $Q_t$ to yield the next step's estimates:

$$
\mathcal{T}Q_t = Q_{t+1} \ .
$$

Because $\mathcal{T}$ is a contraction mapping, applying it to successive Q-tables guarantees that they become strictly closer together in our metric space:

$$
||Q_{t+2} - Q_{t+1}||_\infty = ||\mathcal{T}Q_{t+1} - \mathcal{T}Q_t||_\infty \leq \gamma ||Q_{t+1} - Q_t||_\infty \ .
$$

Since the discount factor satisfies $0 \leq \gamma < 1$, the sequence of Q-tables $\{Q_t\}_{t=0}^\infty$ forms a Cauchy sequence.
By the Banach Fixed-Point Theorem, any Cauchy sequence in a complete metric space converges to a unique limit point.
Therefore, as training time approaches infinity, our estimated Q-table converges uniformly to a unique, optimal Q-table ($Q^*$):

$$
\lim_{t \to \infty} Q_t = Q^* \ .
$$

At this unique limit point, the Bellman operator no longer changes the values in the table, satisfying the fixed-point relation:

$$
\mathcal{T}Q^* = Q^* \ .
$$

This is the Bellman Optimality Equation and the running estimates in our tabular algorithm are guaranteed to converge to the absolute, unique optimal strategy.

#### Limitations of Tabular Q-Learning

In our simple deckbuilder example, there are only two states (low hand value and high hand value) and two actions in each state (buy treasure card and buy score card), creating four entries in the Q-table.
Updating these four entries requires relatively little compute time and resources.
However, computations in the Q-learning algorithm become much more expensive as the number of states or actions increases.
Note also that in "real" games, there will most likely be invalid moves for which the agent cannot make, leading to bounding on the actual number of valid entries in the Q-table.
To analyze the tractability of tabular representation under the curse of dimensionality, we must examine how the number of active, valid state-action pairs in a Q-table is bounded.
For a system with a state space size of $M = |\mathcal{S}|$ and an action space size of $N = |\mathcal{A}|$, the table is rarely a simple, dense $M \times N$ grid, as many state-action pairs are invalid or masked by environmental rules.
Let $A(s)$ be the set of valid actions in state $s$, and let $S(a)$ be the set of states where action $a$ is legal.
With $L$ and $U$ being the lower and upper bounds on the number of entries, the total number of valid Q-table entries, $E$, can be bounded from two perspectives:
1. The State (Row) Perspective:

$$
L_{\text{state}} = M \cdot \min_{s} |A(s)| \quad \text{and} \quad U_{\text{state}} = M \cdot \max_{s} |A(s)|
$$

2. The Action (Column) Perspective:

$$
L_{\text{action}} = N \cdot \min_{a} |S(a)| \quad \text{and} \quad U_{\text{action}} = N \cdot \max_{a} |S(a)|
$$

To find the tightest possible mathematical bounds on the physical table size, these two perspectives must be reconciled.
Because the actual number of entries $E$ must satisfy both sets of bounds simultaneously, we take the maximum of the two lower bounds and the minimum of the two upper bounds:

$$
E \in \Bigg[ \max \Big( L_{\text{state}}, \ L_{\text{action}} \Big), \min \Big( U_{\text{state}}, \ U_{\text{action}} \Big) \Bigg]
$$

In a complex, multi-variable environment like Dominion, as the number of tracked features (such as deck size, individual card counts, and supply piles) grows, the state space size $M$ explodes exponentially.
Because the reconciled lower bound scales directly with $M$, even this highly optimized, restricted state-action interval quickly scales past the physical memory capacity of standard hardware, making explicit lookup tables completely intractable to store or explore.

Each Q-value in the table is typically stored in computer memory as a double-precision floating-point number (which takes up 8 bytes of RAM).
In our toy example with only four entries (two actions for each of two states), storing the table requires very little RAM.
Even for a system with $10^3$ states and $10$ actions, the table has $10,000$ entries, requiring only 80 KB of RAM.
For complex system, like a real game of Dominion, the number of state-action pairs can easily scale into the billions or trillions, requiring hundreds to thousands of GB of RAM just to load the table.

In tabular Q-learning, Q-values for individual state-action pairs do not affect each other.
When one cell in the table is updated, the other cells remain fixed for that update turn.
Therefore, when the agent learns something about action $a_2$ in state $s_3$, it learns nothing about action $a_1$ in state $s_3$ or action $a_2$ in state $s_2$.
In order for the agent to learn about similar states and actions, it must visit those specific cells individually.
For example, in Dominion the hand of [Copper, Silver, Silver, Estate, Estate] is very similar in strategy to a hand of [Silver, Silver, Silver, Estate, Estate].
If the agent has learned the perfect play for the first hand, it still does not know anything about the second hand and must "relearn" similar strategies.
Because of this lack of generalization, tabular Q-learning does not allow the agent to learn that a strategy that is good in one state might also be good in a very similar state.

One way to solve the issues of prohibitive memory demands and lack of generalization is to replace the discrete lookup table in Q-learning with a parameterized function approximator, such as a neural network that maps states to expected action-value estimates (Q-values).
In this framing, different states share weights (parameters) within the neural network, enabling the model to generalize learned knowledge to unseen or highly similar states based on shared structural features.
This architectural shift changes the system's representation complexity.
Instead of storing a discrete estimate for every possible state-action pair, which scales exponentially with the number of state variables at $\mathcal{O}(|\mathcal{S}| \times |\mathcal{A}|)$ parameters, the memory footprint is determined by the number of network weights, scaling at $\mathcal{O}(|\theta|)$.
This completely decouples the storage requirements of our model from the physical size of the state-action space, making complex environments like Dominion tractable to explore and represent.

[Return to Table of Contents](#contents)

---

<a id="deep-q-learning"></a>
## 3. Deep Q-Learning

> ... more writing here ...

---
<!-- > ... this doesn't currently work. it's just a placeholder ...

> **▶ See it run:** the [interactive visualizer](https://johnson-liu-repo.github.io/Dominion_ML/q-learning-visualizer/) runs a real DQN — replay buffer, target network, Adam, optional Double DQN — on the same grid world, so the two approaches can be compared directly. **Technical** mode exposes the network activations, the replay buffer, per-layer gradient norms, and the loss curve; **Compare A/B** trains two agents side by side under different hyperparameters. -->

<a id="from-tables-to-function-approximation"></a>
### 3.1 From Tables to Function Approximation

Instead of storing and retrieving Q-values from a table (i.e. extracting a state-action value from a specific row and column of $Q(s,a)$), Q-values can be computed using a function approximator $Q(s,a;\theta)$ where $\theta$ is a set of free parameters (weights) that can vary to change the mapping from state-action space to Q-values. 
Using a function approximator to map state-action pairs to Q-values can alleviate demands on memory usage.
Rather than needing enough memory to store a maximum of $|\mathcal{S}| \times |\mathcal{A}|$ state-action values, using a function approximator only requires the storage of $P = |\theta|$ parameters.
For a specific approximator, $P$ is fixed even if the number of state-action pairs changes.

In supervised learning, a model's predictions are compared to reference labels and the error between the predicted classifications and expected labels are used to update the model's internal weights.
In usual reinforcement learning, there are no ground-truth labels to calibrate the model.
However, in deep Q-learning, we can use the temporal-difference target as the expected label to optimize the weights in our function approximator.

The mean squared error (MSE) loss being minimized in supervised learning is defined as

$$
L(\theta) = \mathbb{E} \left[ \Big( Y - f (X; \theta) \Big)^2 \right]
$$

where $Y$, $X$, $f (X; \theta)$ are the target, input, and prediction, respectively.
Adapted to Q-learning, the MSE becomes

$$
L_{t}(\theta) = \mathbb{E} \left[ \left( R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a'; \theta) - Q( S_t, A_t; \theta ) \right)^2 \right] \ .
$$

In supervised learning, the target is fixed, not changing as learning progresses.
In Q-learning with function approximation, the target ...



$\nabla \mathbb{E}[f(p)] = \mathbb{E}[\nabla f(p)]$

$\mathbb{E}[cf(p)] = c \mathbb{E}[f(p)]$



<a id="neural-networks"></a>
### 3.2 Neural Networks

> ... more writing here ...

<a id="approximating-action-values"></a>
### 3.3 Approximating Action Values

> ... more writing here ...

<a id="the-deep-q-network"></a>
### 3.4 The Deep Q-Network

> ... more writing here ...

<a id="experience-replay"></a>
### 3.5 Experience Replay

> ... more writing here ...

<a id="target-networks"></a>
### 3.6 Target Networks

> ... more writing here ...

<a id="double-dqn"></a>
### 3.7 Double DQN

> ... more writing here ...

<a id="dueling-dqn"></a>
### 3.8 Dueling DQN

> ... more writing here ...

<a id="legal-action-masking"></a>
### 3.9 Legal-Action Masking

> ... more writing here ...

---

<a id="deep-q-learning-for-dominion"></a>
## 4. Deep Q-Learning for Dominion

> ... more writing here ...

<a id="why-dominion-is-a-reinforcement-learning-problem"></a>
### 4.1 Why Dominion Is a Reinforcement-Learning Problem

> ... more writing here ...

<a id="dominion-as-a-markov-decision-process"></a>
### 4.2 Dominion as a Markov Decision Process

> ... more writing here ...

<a id="state-representation"></a>
### 4.3 State Representation

> ... more writing here ...

<a id="action-representation"></a>
### 4.4 Action Representation

> ... more writing here ...

<a id="reward-design"></a>
### 4.5 Reward Design

> ... more writing here ...

<a id="opponent-policies"></a>
### 4.6 Opponent Policies

> ... more writing here ...

<a id="curriculum-learning"></a>
### 4.7 Curriculum Learning

> ... more writing here ...

<a id="agent-architecture"></a>
### 4.8 Agent Architecture

> ... more writing here ...

<a id="training-procedure"></a>
### 4.9 Training Procedure

> ... more writing here ...

<a id="evaluation"></a>
### 4.10 Evaluation

> ... more writing here ...

<a id="current-limitations-and-future-work"></a>
### 4.11 Current Limitations and Future Work

> ... more writing here ...



</div>



<!-- # Dominion ML — Reinforcement Learning for Dominion

Outdated from here on

Dominion ML is a work-in-progress reinforcement-learning project for training agents to play the deck-building game **Dominion**. The repository layers a Gymnasium-style buy-phase environment, a Dueling/Double DQN training loop, diagnostics tooling, and replay visualization on top of a bundled copy of [Pyminion](https://github.com/evanofslack/pyminion).

## Current status

The current codebase is an experimental buy-phase RL stack rather than a finished Dominion-playing agent.

- **Game engine:** the repository vendors Pyminion under `pyminion_master/` and uses it to run two-player Dominion games.
- **Supported RL environment:** `DominionBuyPhaseEnv` exposes only the RL agent's buy decision. Action, treasure, cleanup, and the opponent turn are handled internally between environment steps.
- **Player count:** training currently supports exactly one scripted opponent, so games are always two-player: the RL agent plus one opponent bot.
- **Card set:** the training entry point currently exposes `BASE_CARDS` as the configured card-set key.
- **Opponent bots:** the supported opponent names in the training config are `BigMoney` and `BigMoneyUltimate`.
- **Agent/trainer:** `src/agent_rl/train_dqn.py` implements a Dueling DQN with legal-action masking, replay buffer learning, target-network updates, checkpointing, resume/continuation support, and optional diagnostics.
- **Repository tests:** the checked-in tests cover environment card-count behavior and replay-state serialization/reconstruction.
- **Known limitations:** the project does not yet expose a full action-phase RL policy, does not yet evaluate against a broad benchmark suite, and does not currently include a checked-in `config/train_agent.json`; use `config/train_agent_example.txt` as the template/reference when creating one locally.

## Repository layout

```text
.
├── README.md
├── config/
│   └── train_agent_example.txt        # Documented JSON config examples
├── data/training/training_010/        # Checked-in sample diagnostics from an earlier run
├── docs/                              # Research notes, reports, images; served by GitHub Pages
│   ├── index.html                     # Pages landing page
│   ├── images/                        # README figures
│   └── q-learning-visualizer/
│       ├── index.html                 # CDN loader (React, Recharts, Tailwind, Babel)
│       └── app.jsx                    # Interactive Q-learning/DQN visualizer
├── pyminion_master/                   # Vendored Pyminion engine and tests
├── replay_viewer/
│   └── dominion_replay_viewer.html    # Browser-based JSONL replay viewer
├── scripts/
│   ├── train_agent.py                 # Training CLI; reads a JSON config
│   ├── analyze_midgame_policy.py      # Policy-analysis helper
│   ├── generate_diagnostics_report.py # Builds text summaries from diagnostics CSVs
│   ├── plot_diagnostics.py            # Builds diagnostics plots
│   ├── plot_episode_metrics.py        # Plots reward/score-diff episode metrics
│   ├── plot_final_deck_card_trends.py # Analyzes deck-composition trends
│   └── reorganize_run_artifacts.py    # Moves run outputs into tiered folders
├── src/agent_rl/
│   ├── card_catalog.py                # Base-card action/observation catalog
│   ├── diagnostics.py                 # Training diagnostics collectors/rollups
│   ├── dominion_env.py                # Gymnasium buy-phase environment
│   ├── dominion_env_factory.py        # Environment factory
│   ├── dummie_bot.py                  # RL-agent bot shim used by the environment
│   ├── replay_state.py                # Replay-state snapshot/reconstruction helpers
│   ├── train_dqn.py                   # Dueling/Double DQN trainer
│   ├── training_io.py                 # Run directories, CSV/JSONL/checkpoint I/O
│   └── wrappers.py                    # Environment alias/future wrapper hook
├── tests/
│   ├── test_dominion_env_counts.py
│   └── test_replay_state.py
└── writeup.md                         # Project writeup/notes
```

## Environment and dependencies

There is no root-level dependency lockfile yet. The current Python code imports the following major packages:

- `gymnasium`
- `numpy`
- `torch`
- `pandas`
- `matplotlib`
- `pytest` for tests

A typical local setup is:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install gymnasium numpy torch pandas matplotlib pytest
```

The vendored Pyminion package is imported directly from the repository (`pyminion_master`) by the project scripts and tests.

## Running tests

From the repository root:

```bash
python -m pytest tests
```

You can also run the vendored Pyminion test suite separately if you are changing Pyminion itself:

```bash
python -m pytest pyminion_master/tests
```


## Training workflow

The training CLI expects a JSON config file. By default it looks for `config/train_agent.json`, which is intentionally not checked in at the moment. Create it from the examples documented in `config/train_agent_example.txt`.

Minimal example:

```json
{
  "cards": "BASE_CARDS",
  "seed": 4991,
  "opponent_bots": ["BigMoney"],
  "output_dir": "data/training",
  "run_dir": null,
  "resume_from": null,
  "continue_training": {
    "enabled": false,
    "checkpoint_path": null,
    "output_dir": null,
    "run_dir": null,
    "inherit_optimizer_state": true,
    "inherit_epsilon_schedule": true
  },
  "training": {
    "episodes": 100,
    "turn_limit": 250,
    "batch_size": 64,
    "gamma": 0.99,
    "epsilon": 1.0,
    "eps_decay": 0.9995,
    "eps_min": 0.05,
    "target_update": 1000,
    "checkpoint_every": 200,
    "latest_every": 1,
    "save_turns": true,
    "save_turns_every": 100,
    "progress_bar": true,
    "enable_diagnostics": true
  }
}
```

Run training with:

```bash
python scripts/train_agent.py --config config/train_agent.json
```

### Resuming and continuing training

The trainer supports two checkpoint workflows:

1. **In-place resume** with the top-level `resume_from` field. This continues writing artifacts into the source run directory inferred from the checkpoint path.
2. **Forked continuation** with `continue_training.enabled: true`. This loads an old checkpoint but writes new artifacts to a new run directory, optionally inheriting optimizer state and/or epsilon schedule.

See `config/train_agent_example.txt` for complete examples of both workflows.

## Training artifacts

Runs are written under `data/training/training_XXX/` unless `run_dir` chooses a specific location. The writer creates or updates these artifacts:

| Path | Purpose |
| --- | --- |
| `episode_data_over_time.csv` | Per-episode reward, score, epsilon, loss, and timing summary. |
| `model_weights_over_time.csv` | Index of saved checkpoints by episode. |
| `final_decks.json` | End-of-episode deck snapshots. |
| `episodes/.../episode_XXXXXX_turns.jsonl` | Optional turn/replay logs, stored in tiered episode folders. |
| `checkpoints/checkpoint_latest.pt` | Latest checkpoint for resume. |
| `checkpoints/checkpoint_ep_*/checkpoint_ep_XXXXXX.pt` | Periodic checkpoints in tiered checkpoint folders. |
| `continuation_metadata.json` | Provenance metadata for forked continuation runs. |
| `diagnostics/*.csv` | Optional diagnostic CSVs when diagnostics are enabled. |

The repository currently includes sample diagnostics from `data/training/training_010/` but does not include full model checkpoints.

## Diagnostics and analysis

Enable diagnostics with:

```json
{
  "training": {
    "enable_diagnostics": true
  }
}
```

Then use the analysis scripts against a run's diagnostics folder:

```bash
python scripts/plot_diagnostics.py data/training/training_010/diagnostics
python scripts/generate_diagnostics_report.py data/training/training_010/diagnostics
```

The diagnostics pipeline can produce/consume:

- `episode_summary.csv`
- `buy_decisions.csv`
- `rolling_metrics.csv`
- `coin_bucket_summary.csv`
- `training_step_metrics.csv`
- generated plots under `results/plots/`
- a generated text report under `results/diagnostics_report.txt`

For short runs, treat diagnostics as sanity checks rather than evidence of stable learning.

## Replay viewer

`replay_viewer/dominion_replay_viewer.html` is a standalone browser viewer for turn JSONL logs written by training runs. Open it in a browser and load a generated `episode_XXXXXX_turns.jsonl` file from a run's `episodes/` tree.

## Q-learning visualizer (GitHub Pages)

`docs/q-learning-visualizer/` is a teaching companion to the write-up above: an interactive grid world where a tabular Q-learner or a Deep Q-Network learns from scratch. It is published at **[johnson-liu-repo.github.io/Dominion_ML/q-learning-visualizer/](https://johnson-liu-repo.github.io/Dominion_ML/q-learning-visualizer/)**.

It is deliberately build-free. `index.html` pulls React, Recharts, Tailwind, and Babel from pinned CDN versions and compiles `app.jsx` in the browser, so deploying is just committing the two files — there is no `npm install`, no bundler, and no CI step. The cost is a few seconds of in-browser compilation on first load, covered by a splash screen.

Because the browser fetches `app.jsx` over the network, opening `index.html` directly from disk (`file://`) will not work. Serve the folder instead:

```bash
python -m http.server 8000 --directory docs
# then open http://localhost:8000/q-learning-visualizer/
```

To regenerate the README screenshot after UI changes, capture the page at 1600×880 with the agent trained (click **+5k steps** a few times) and save it over `docs/images/q-learning-visualizer.png`.

## Implementation notes

### Environment step semantics

One RL `env.step(action)` corresponds to one buy decision by the RL agent. The environment then advances the game through cleanup and the opponent's turn until the next RL buy decision or terminal state. Observations combine supply counts, agent hand counts, agent owned-zone counts, opponent owned-zone counts, and scalar turn/economy/score features.

### Action legality

The action space has one action per configured card plus one pass action. Legal-action masking prevents the trainer from selecting or bootstrapping against impossible buys; pass is always legal.

### DQN design

The current neural-network baseline is a Dueling DQN MLP with:

- input `LayerNorm`
- three shared fully connected ReLU layers
- separate value and advantage heads
- epsilon-greedy exploration over legal actions only
- replay-buffer sampling
- Double DQN target computation
- periodic hard target-network syncs

## Near-term project direction

- Add a checked-in dependency specification for the root project.
- Add a checked-in starter JSON config or config-generation helper.
- Expand automated tests around trainer I/O, checkpoint resume, and diagnostics.
- Evaluate learned policies against scripted baselines over repeated seeded games.
- Extend beyond buy-phase-only control toward action/buy multi-phase agents. -->
