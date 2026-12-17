![SpellVision Banner](assets/spellvision_banner.png)
# SpellVision – AI-Powered Fantasy Spell Battle Game

### Cast Your Spells. Challenge the Dark Sorcerer. Let AI Shape the Battle.

**SpellVision** is an interactive, AI-powered fantasy battle game that transforms real-time hand gestures into magical spellcasting actions. By combining Deep Learning, Computer Vision and Game Development, the project creates an immersive experience where players can control magical abilities using their hands instead of traditional keyboard-based commands.

Step into a fantasy arena, master six elemental abilities and face the Dark Sorcerer — an adaptive AI opponent designed to respond to the player's actions, defend itself and fight strategically.

---

## Project Overview

SpellVision explores the practical application of Artificial Intelligence and Deep Learning through an interactive gaming environment.

The system uses a webcam to capture the player's hand gestures. MediaPipe extracts hand landmarks, which are processed by a trained Deep Learning model to identify the intended spell. The recognised gesture is then translated into an in-game action using Pygame.

Unlike conventional games that rely entirely on keyboard or mouse inputs, SpellVision introduces a gesture-controlled interaction system that connects human movement with intelligent game mechanics.

**The core idea:** Turn your hand into a spellcasting controller.

## Gameplay Screenshots

## Gameplay Screenshots

![Screenshot 1](assets/screenshots/Screenshot%202026-10-26%20220128.png)

![Screenshot 2](assets/screenshots/Screenshot%202026-12-17%20150702.png)

![Screenshot 3](assets/screenshots/Screenshot%202026-12-17%20150850.png)

![Screenshot 4](assets/screenshots/Screenshot%202026-12-17%20150925.png)

![Screenshot 5](assets/screenshots/Screenshot%202026-12-17%20151028.png)
## Magical Abilities

The game features six distinct magical abilities, each represented by a different hand gesture.

| Spell | Ability |
|---|---|
| Fire | Launches an offensive fire attack. |
| Ice | Casts an ice-based attack. |
| Lightning | Delivers a powerful lightning attack. |
| Wind | Unleashes a wind-based attack. |
| Shield | Activates a defensive ability. |
| Heal | Restores the player's health. |

Each recognised gesture triggers its corresponding magical action during the battle.

## Artificial Intelligence & Deep Learning

One of the main components of SpellVision is its hand gesture recognition system.

The project follows a landmark-based recognition approach, where hand movement and finger positions are represented through numerical landmark coordinates.

### Gesture Recognition Pipeline

1. **Webcam Input:** Captures the player's hand movements in real time.
2. **Hand Detection:** MediaPipe identifies and tracks hand landmarks.
3. **Landmark Extraction:** Hand landmark information is converted into numerical features.
4. **Deep Learning Classification:** A trained TensorFlow/Keras model classifies the extracted features into one of the six spell categories.
5. **Game Interaction:** The predicted class is mapped to its corresponding spell action in the game.

### AI Model

- Framework: TensorFlow / Keras
- Input: Extracted hand landmark features
- Classification: Six magical gesture categories
- Recognition: Real-time gesture-based spell control

This approach demonstrates how Deep Learning can be integrated with Computer Vision to create an interactive application.

## The Dark Sorcerer – AI Opponent

The Dark Sorcerer is the computer-controlled opponent in SpellVision.

Rather than behaving as a completely random enemy, the opponent uses adaptive decision-making mechanics to make battles more engaging.

### AI Behaviour

- **Adaptive Attacks:** Selects offensive abilities based on battle conditions.
- **Pattern Awareness:** Observes the player's recent spell history to estimate likely attack patterns.
- **Predictive Defence:** Can prepare defensive shielding when it identifies a sufficiently strong pattern.
- **Self-Healing:** Restores its health when it reaches critical health conditions.
- **Battle Phases:** Changes its behaviour as the battle progresses.
- **Rage Mechanic:** Becomes more aggressive during certain battle conditions.
- **Spell Combinations:** Uses selected spell sequences to create more challenging encounters.

The opponent's pattern prediction is based on recent attack history and is a rule-based game mechanic, not a separate machine-learning prediction model.

## Gameplay Experience

SpellVision combines gesture recognition with an interactive fantasy battle environment.

The gameplay includes:

- Real-time webcam-based spellcasting.
- Player and enemy health management.
- Magical attack and defence effects.
- Health restoration abilities.
- An adaptive computer-controlled opponent.
- Battle progression and changing enemy behaviour.
- Animated spell effects and a fantasy arena environment.

The objective is to use recognised gestures strategically, manage health and defeat the Dark Sorcerer.

## Technologies & Tools

| Technology | Application |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep Learning model |
| MediaPipe | Hand detection and landmark extraction |
| OpenCV | Webcam input and image processing |
| Pygame | Game development, rendering and interaction |
| NumPy | Numerical data processing |
| VS Code | Development environment |
| Google Colab | Model training and experimentation |

## System Architecture

```text
             PLAYER
                |
                v
          WEBCAM INPUT
                |
                v
       MEDIAPIPE HAND TRACKING
                |
                v
       LANDMARK EXTRACTION
                |
                v
       DEEP LEARNING MODEL
          (TensorFlow)
                |
                v
       GESTURE CLASSIFICATION
                |
                v
        SPELL IDENTIFICATION
                |
                v
         PYGAME ENGINE
                |
          +-----+-----+
          |           |
          v           v
     PLAYER ACTION   GAME STATE
          |           |
          v           v
      SPELL CAST   DARK SORCERER
                      AI
                       |
                       v
                BATTLE RESPONSE
```

## Project Structure

```text
SpellVision/
│
├── assets/
│   ├── arena.png
│   ├── player_mage.png
│   ├── dark_sorcerer.png
│   ├── fire_spell.png
│   ├── ice_spell.png
│   ├── lightning_spell.png
│   ├── wind_spell.png
│   ├── shield_spell.png
│   └── heal_spell.png
│
├── dark_arena.py
├── SpellVision_MLP_BothHands.keras
├── hand_landmarker.task
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above is illustrative. Keep the actual folder paths consistent with the paths used in your Python code.*

## Installation & Setup

### Prerequisites

- Python 3.12
- Webcam
- Visual Studio Code (recommended)

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project

```bash
cd SpellVision
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Game

```bash
python dark_arena.py
```

Allow webcam access when prompted.

## Project Objectives

- Explore practical applications of Deep Learning.
- Implement real-time hand gesture recognition.
- Integrate Computer Vision with interactive game development.
- Develop a gesture-controlled gaming experience.
- Implement adaptive AI behaviour in a computer-controlled opponent.
- Demonstrate how multiple technologies can work together in a single application.

## Future Enhancements

- Improve gesture recognition under different lighting conditions.
- Expand the range of magical abilities.
- Introduce additional battle arenas and opponents.
- Enhance the opponent's adaptive decision-making.
- Improve spell animations and visual effects.
- Add additional gameplay modes and difficulty levels.

## Project Information

**Project Name:** SpellVision  
**Domain:** Artificial Intelligence & Deep Learning  
**Specialization:** AI, Robotics and IoT  
**Application:** Gesture-Controlled Fantasy Battle Game  
**Development Language:** Python

## Developer

Developed as an academic project exploring the integration of Deep Learning, Computer Vision and interactive game development.

---

### SpellVision

**Where Hand Gestures Become Magic, and Artificial Intelligence Becomes Your Opponent.**
