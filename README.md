# Mathematics Portfolio

I am a Mathematics for Engineering undergraduate at Politecnico di Torino. This repository collects two strands of my work: **mathematical animations** written in Python with Manim, focused on clear visual storytelling and rigorous analytical accuracy, and **AI-assisted mathematics**, where I coordinate several AI systems to attack open problems and check every result with independent reviews, SAT certificates and Lean proofs.

I previously contributed mathematical animations in Python and Manim to KerPoliTO, the mathematics outreach team at Politecnico di Torino, including integral visualizations for the Integration Bee.

---

## Contents
* [Mathematical Animation](#mathematical-animation)
* [AI-Assisted Mathematics](#ai-assisted-mathematics)
* [Tools](#tools)

---

## Mathematical Animation

### 1. Vector Calculus: Green's & Stokes' Theorems (KerPolito Outreach)
* **Status:** Work in Progress
* **Code:** [`green_stokes(unfinished)`](<./green_stokes(unfinished)>). Includes the 12-scene source, rendering commands, and mathematical checks.

**Mathematical Focus:** A step-by-step visual breakdown of multivariable calculus theorems. 

![Gif1](assets/preview_green_stokes.gif)
![Gif2](assets/preview_green_stokes2.gif)
![Gif3](assets/preview_green_stokes3.gif)

### 2. Fourier Series Analytical Visualization
* **Status:** Completed
* **Code:** [`/fourier_series`](./fourier_series)
* **Final Video** [Final Video on Youtube (in italian)](https://youtu.be/p988GhnbYUo)

**Mathematical Focus:** A deep dive into the mechanics of Fourier Series, breaking down complex waveforms into rotating epicycles.


### 3. Integration Bee Visualizations
* **Status:** Work in Progress
* **Code:** [`/integration_bee`](./integration_bee)


**Mathematical Focus:** Dynamic visualizations of complex integrals and problem-solving strategies.

---

## AI-Assisted Mathematics

### 4. Multi-Agent Workflow for Open Problems
* **Status:** In use
* **Code & write-up:** [`/ai-math-workflow`](./ai-math-workflow)

**Focus:** A model-agnostic pipeline with explicit roles: Claude orchestrates and verifies, Codex computes and formalizes, Gemini scouts recent arXiv papers, and two models from different providers review every decisive step blind. Before any attempt, an automatic check confirms that the problem is still open; afterwards, results are backed by programs, SAT certificates with DRAT proofs, and Lean 4 formalizations.

**Highlights:**
* An **NP-completeness reduction from 3-SAT** for an open problem from a recent arXiv preprint, confirmed by two independent blind reviews, with the central equivalence formalized in **Lean 4 + Mathlib** (no `sorry`). Details will be shared at a later stage.
* A systematic pass over the **616 open Erdős problems** and four benchmark rounds, reported honestly: what worked, what did not, and what each model is actually good at.

---

## Tools

### 5. Vorssaint Fork: AI Usage at a Glance on the macOS Notch
* **Status:** In daily use (personal build)
* **Upstream project:** [vorssaint/vorssaint-utils](https://github.com/vorssaint/vorssaint-utils)

**Focus:** A Swift/SwiftUI fork of a macOS notch utility, adapted to a workflow that runs several AI subscriptions at once:
* **Claude and Codex side by side:** one usage ring on each side of the notch, with a wider notch layout when the option is on.
* **Antigravity (Gemini) quota card:** read from the local language server of the app, with no cloud credentials, shown as a compact row with hours to reset and a marker for elapsed time.
* **Reset countdowns** on every usage card, including narrow layouts.
* Kept in sync with upstream releases through merges, with the test suite run before each install.

---

## Technical Stack & Workflow
* **Animation:** Manim (Community Edition), Python 3.x, LaTeX; object-oriented design, custom `Mobject` creation, dynamic `ValueTracker` implementations.
* **Formal verification & computation:** Lean 4 + Mathlib, SAT solving (kissat, drat-trim), exhaustive search with certificates.
* **AI tooling:** Claude Code, Codex CLI, Gemini (Antigravity), coordinated through role-based instructions shared by all agents.
* **macOS:** Swift, SwiftUI.

## Local Setup (Manim projects)
To run the scripts in this repository locally, ensure you have Manim installed and your environment configured.

1. Clone the repository: `git clone https://github.com/kecco06500/portfolio.git`
2. Open the Green–Stokes project: `cd 'portfolio/green_stokes(unfinished)'`
3. Install its Python dependencies: `python3 -m pip install -r requirements.txt` (Manim also requires its system dependencies, including LaTeX for formulas).
4. List the available scenes: `python3 render.py --list`
5. Render a preview: `python3 render.py StokesSurface --preview`
