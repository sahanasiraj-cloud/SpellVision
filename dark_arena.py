# ============================================================
# SPELLVISION — DARK ARCANE ARENA
# FINAL VISUAL + COMPETITIVE BUILD
# ============================================================

import pygame
import cv2
import mediapipe as mp
import tensorflow as tf
import numpy as np
import time
import random
import math
import sys
import os
from collections import deque, Counter


# ============================================================
# SETTINGS
# ============================================================

WIDTH = 1280
HEIGHT = 720
FPS = 60

MODEL_PATH = "SpellVision_MLP_BothHands.keras"
TASK_PATH = "hand_landmarker.task"

ASSET_FOLDER = "assets"

CLASS_NAMES = [
    "FIRE",
    "HEAL",
    "ICE",
    "LIGHTNING",
    "SHIELD",
    "WIND"
]

ATTACK_SPELLS = [
    "FIRE",
    "ICE",
    "LIGHTNING",
    "WIND"
]


# ============================================================
# DAMAGE
# ============================================================

PLAYER_DAMAGE = {
    "FIRE": 20,
    "ICE": 15,
    "LIGHTNING": 30,
    "WIND": 15
}

AI_DAMAGE = {
    "FIRE": 18,
    "ICE": 14,
    "LIGHTNING": 27,
    "WIND": 16
}


# ============================================================
# MANA COST
# ============================================================

MANA_COST = {
    "FIRE": 18,
    "HEAL": 30,
    "ICE": 20,
    "LIGHTNING": 38,
    "SHIELD": 24,
    "WIND": 16
}


# ============================================================
# COOLDOWNS
# ============================================================

SPELL_COOLDOWN = {
    "FIRE": 1.4,
    "HEAL": 5.0,
    "ICE": 2.0,
    "LIGHTNING": 4.0,
    "SHIELD": 3.0,
    "WIND": 1.5
}

CONFIDENCE_THRESHOLD = 0.72
STABLE_FRAMES = 5

MAX_MANA = 100
MANA_REGEN_PER_SECOND = 13

RELEASE_FRAMES_REQUIRED = 4


# ============================================================
# PYGAME
# ============================================================

pygame.init()

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

pygame.display.set_caption(
    "SpellVision — Dark Arcane Arena"
)

clock = pygame.time.Clock()


# ============================================================
# FONTS
# ============================================================

font_tiny = pygame.font.SysFont(
    "arial",
    13
)

font_small = pygame.font.SysFont(
    "arial",
    16
)

font_medium = pygame.font.SysFont(
    "arial",
    21,
    bold=True
)

font_large = pygame.font.SysFont(
    "arial",
    32,
    bold=True
)

font_title = pygame.font.SysFont(
    "georgia",
    40,
    bold=True
)

font_huge = pygame.font.SysFont(
    "georgia",
    70,
    bold=True
)


# ============================================================
# LOAD IMAGE FUNCTION
# ============================================================

def load_image(filename, size=None):

    path = os.path.join(
        ASSET_FOLDER,
        filename
    )

    try:

        image = pygame.image.load(
            path
        ).convert_alpha()

        if size is not None:

            image = pygame.transform.smoothscale(
                image,
                size
            )

        print(
            f"Loaded asset: {filename}"
        )

        return image

    except Exception as error:

        print(
            f"Could not load {filename}: {error}"
        )

        return None


# ============================================================
# LOAD VISUAL ASSETS
# ============================================================

arena_image = load_image(
    "arena.png",
    (WIDTH, HEIGHT)
)

player_mage_image = load_image(
    "player_mage.png"
)

dark_sorcerer_image = load_image(
    "dark_sorcerer.png"
)

fire_image = load_image(
    "fire_spell.png"
)

ice_image = load_image(
    "ice_spell.png"
)

lightning_image = load_image(
    "lightning_spell.png"
)

wind_image = load_image(
    "wind_spell.png"
)

shield_image = load_image(
    "shield_spell.png"
)

heal_image = load_image(
    "heal_spell.png"
)


SPELL_IMAGES = {
    "FIRE": fire_image,
    "ICE": ice_image,
    "LIGHTNING": lightning_image,
    "WIND": wind_image
}


# ============================================================
# LOAD DEEP LEARNING MODEL
# ============================================================

print(
    "Loading SpellVision Both-Hands model..."
)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print(
    "SpellVision MLP loaded!"
)


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = (
    mp.tasks.vision.HandLandmarker
)

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)


options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=TASK_PATH
    ),

    running_mode=VisionRunningMode.VIDEO,

    num_hands=1,

    min_hand_detection_confidence=0.3,

    min_hand_presence_confidence=0.3,

    min_tracking_confidence=0.3
)


landmarker = (
    HandLandmarker.create_from_options(
        options
    )
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print(
        "Camera could not open."
    )

    sys.exit()


camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)


# ============================================================
# LANDMARK NORMALIZATION
# SAME NORMALIZATION USED DURING TRAINING
# ============================================================

def normalize_landmarks(sample):

    landmarks = sample.reshape(
        21,
        3
    ).copy()

    # Wrist becomes origin
    landmarks = (
        landmarks -
        landmarks[0]
    )

    # Normalize hand size
    scale = np.max(
        np.linalg.norm(
            landmarks,
            axis=1
        )
    )

    if scale > 0:

        landmarks = (
            landmarks /
            scale
        )

    return landmarks.flatten()


# ============================================================
# BASIC UTILITIES
# ============================================================

def clamp(
    value,
    minimum,
    maximum
):

    return max(
        minimum,
        min(
            maximum,
            value
        )
    )


def draw_text(
    text,
    font,
    color,
    x,
    y,
    center=False
):

    surface = font.render(
        str(text),
        True,
        color
    )

    rect = surface.get_rect()

    if center:

        rect.center = (
            x,
            y
        )

    else:

        rect.topleft = (
            x,
            y
        )

    screen.blit(
        surface,
        rect
    )


# ============================================================
# GLOW EFFECT
# ============================================================

def glow_circle(
    surface,
    position,
    radius,
    color
):

    radius = int(radius)

    if radius <= 0:
        return

    glow = pygame.Surface(
        (
            radius * 6,
            radius * 6
        ),
        pygame.SRCALPHA
    )

    center = (
        glow.get_width() // 2,
        glow.get_height() // 2
    )

    for multiplier, alpha in [

        (2.7, 12),
        (2.2, 20),
        (1.7, 35),
        (1.3, 60)

    ]:

        pygame.draw.circle(
            glow,
            (*color, alpha),
            center,
            int(
                radius *
                multiplier
            )
        )

    pygame.draw.circle(
        glow,
        (*color, 240),
        center,
        radius
    )

    surface.blit(
        glow,
        (
            position[0] -
            center[0],

            position[1] -
            center[1]
        )
    )


# ============================================================
# IMAGE GLOW
# ============================================================

def draw_glowing_image(
    image,
    center,
    size,
    glow_color=None,
    glow_radius=25,
    alpha=255,
    angle=0
):

    if image is None:
        return

    if glow_color is not None:

        glow_circle(
            screen,
            center,
            glow_radius,
            glow_color
        )

    scaled = pygame.transform.smoothscale(
        image,
        (
            max(1, int(size[0])),
            max(1, int(size[1]))
        )
    )

    if angle != 0:

        scaled = pygame.transform.rotate(
            scaled,
            angle
        )

    if alpha < 255:

        scaled = scaled.copy()

        scaled.set_alpha(
            max(
                0,
                min(
                    255,
                    int(alpha)
                )
            )
        )

    rect = scaled.get_rect(
        center=center
    )

    screen.blit(
        scaled,
        rect
    )
    # ============================================================
# PARTICLE SYSTEM
# ============================================================

class Particle:

    def __init__(
        self,
        x,
        y,
        color,
        vx=None,
        vy=None,
        life=0.8,
        size=None,
        gravity=0
    ):

        self.x = x
        self.y = y
        self.color = color

        if vx is None:
            vx = random.uniform(-120, 120)

        if vy is None:
            vy = random.uniform(-120, 120)

        if size is None:
            size = random.randint(3, 8)

        self.vx = vx
        self.vy = vy

        self.life = life
        self.max_life = life

        self.size = size
        self.gravity = gravity


    def update(self, dt):

        self.x += self.vx * dt
        self.y += self.vy * dt

        self.vy += self.gravity * dt

        self.vx *= 0.985
        self.vy *= 0.985

        self.life -= dt


    def draw(self, target_surface):

        if self.life <= 0:
            return

        ratio = max(
            0,
            self.life / self.max_life
        )

        radius = max(
            1,
            int(self.size * ratio)
        )

        alpha = int(
            255 * ratio
        )

        temp = pygame.Surface(
            (
                radius * 8,
                radius * 8
            ),
            pygame.SRCALPHA
        )

        center = (
            temp.get_width() // 2,
            temp.get_height() // 2
        )

        # Outer glow
        pygame.draw.circle(
            temp,
            (*self.color, max(0, alpha // 6)),
            center,
            radius * 3
        )

        pygame.draw.circle(
            temp,
            (*self.color, max(0, alpha // 3)),
            center,
            radius * 2
        )

        # Bright particle core
        pygame.draw.circle(
            temp,
            (*self.color, alpha),
            center,
            radius
        )

        target_surface.blit(
            temp,
            (
                int(self.x - center[0]),
                int(self.y - center[1])
            )
        )


particles = []


# ============================================================
# PARTICLE BURST
# ============================================================

def create_explosion(
    x,
    y,
    color,
    amount=40,
    speed_min=80,
    speed_max=330
):

    for _ in range(amount):

        angle = random.uniform(
            0,
            math.pi * 2
        )

        speed = random.uniform(
            speed_min,
            speed_max
        )

        particles.append(
            Particle(
                x,
                y,
                color,

                math.cos(angle) * speed,
                math.sin(angle) * speed,

                random.uniform(
                    0.45,
                    1.15
                ),

                random.randint(
                    3,
                    10
                )
            )
        )


# ============================================================
# FIRE EMBERS
# ============================================================

def create_fire_embers(
    x,
    y,
    amount=25
):

    colors = [
        (255, 60, 10),
        (255, 120, 15),
        (255, 190, 40),
        (255, 230, 120)
    ]

    for _ in range(amount):

        particles.append(
            Particle(
                x + random.randint(-20, 20),
                y + random.randint(-20, 20),

                random.choice(colors),

                random.uniform(
                    -150,
                    150
                ),

                random.uniform(
                    -260,
                    -40
                ),

                random.uniform(
                    0.5,
                    1.2
                ),

                random.randint(
                    3,
                    8
                ),

                gravity=100
            )
        )


# ============================================================
# ICE SHARDS
# ============================================================

def create_ice_shards(
    x,
    y,
    amount=30
):

    colors = [
        (80, 190, 255),
        (120, 230, 255),
        (210, 250, 255),
        (255, 255, 255)
    ]

    for _ in range(amount):

        angle = random.uniform(
            0,
            math.pi * 2
        )

        speed = random.uniform(
            120,
            380
        )

        particles.append(
            Particle(
                x,
                y,
                random.choice(colors),

                math.cos(angle) * speed,
                math.sin(angle) * speed,

                random.uniform(
                    0.45,
                    1.0
                ),

                random.randint(
                    3,
                    9
                ),

                gravity=80
            )
        )


# ============================================================
# LIGHTNING SPARKS
# ============================================================

def create_lightning_sparks(
    x,
    y,
    amount=38
):

    colors = [
        (255, 255, 255),
        (180, 220, 255),
        (150, 110, 255),
        (230, 180, 255)
    ]

    for _ in range(amount):

        angle = random.uniform(
            0,
            math.pi * 2
        )

        speed = random.uniform(
            180,
            500
        )

        particles.append(
            Particle(
                x,
                y,
                random.choice(colors),

                math.cos(angle) * speed,
                math.sin(angle) * speed,

                random.uniform(
                    0.25,
                    0.75
                ),

                random.randint(
                    2,
                    6
                )
            )
        )


# ============================================================
# WIND PARTICLES
# ============================================================

def create_wind_burst(
    x,
    y,
    amount=32
):

    colors = [
        (150, 255, 230),
        (100, 230, 220),
        (210, 255, 245),
        (180, 245, 255)
    ]

    for _ in range(amount):

        angle = random.uniform(
            0,
            math.pi * 2
        )

        speed = random.uniform(
            100,
            300
        )

        particles.append(
            Particle(
                x,
                y,
                random.choice(colors),

                math.cos(angle) * speed,
                math.sin(angle) * speed,

                random.uniform(
                    0.4,
                    0.9
                ),

                random.randint(
                    2,
                    7
                )
            )
        )


# ============================================================
# HEAL PARTICLES
# ============================================================

def create_heal_particles(
    x,
    y,
    amount=35
):

    colors = [
        (70, 255, 130),
        (130, 255, 170),
        (220, 255, 180),
        (255, 230, 100)
    ]

    for _ in range(amount):

        particles.append(
            Particle(
                x + random.randint(-65, 65),
                y + random.randint(-20, 50),

                random.choice(colors),

                random.uniform(
                    -25,
                    25
                ),

                random.uniform(
                    -180,
                    -70
                ),

                random.uniform(
                    0.8,
                    1.6
                ),

                random.randint(
                    3,
                    8
                )
            )
        )


# ============================================================
# FLOATING DAMAGE / HEAL TEXT
# ============================================================

class FloatingText:

    def __init__(
        self,
        text,
        x,
        y,
        color,
        big=False
    ):

        self.text = str(text)

        self.x = x
        self.y = y

        self.color = color

        self.life = 1.25
        self.max_life = 1.25

        self.big = big


    def update(self, dt):

        self.y -= 55 * dt

        self.life -= dt


    def draw(self, target_surface):

        if self.life <= 0:
            return

        ratio = max(
            0,
            self.life / self.max_life
        )

        alpha = int(
            255 * ratio
        )

        font = (
            font_large
            if self.big
            else font_medium
        )

        text_surface = font.render(
            self.text,
            True,
            self.color
        )

        text_surface.set_alpha(
            alpha
        )

        # Black shadow
        shadow = font.render(
            self.text,
            True,
            (0, 0, 0)
        )

        shadow.set_alpha(
            alpha
        )

        rect = text_surface.get_rect(
            center=(
                int(self.x),
                int(self.y)
            )
        )

        shadow_rect = shadow.get_rect(
            center=(
                int(self.x + 3),
                int(self.y + 3)
            )
        )

        target_surface.blit(
            shadow,
            shadow_rect
        )

        target_surface.blit(
            text_surface,
            rect
        )


floating_texts = []


def add_damage_text(
    damage,
    x,
    y,
    critical=False
):

    if critical:

        floating_texts.append(
            FloatingText(
                f"CRITICAL -{damage}",
                x,
                y,
                (255, 210, 60),
                True
            )
        )

    else:

        floating_texts.append(
            FloatingText(
                f"-{damage}",
                x,
                y,
                (255, 80, 80),
                True
            )
        )


def add_heal_text(
    amount,
    x,
    y
):

    floating_texts.append(
        FloatingText(
            f"+{amount} HP",
            x,
            y,
            (100, 255, 140),
            True
        )
    )


def add_block_text(
    x,
    y
):

    floating_texts.append(
        FloatingText(
            "BLOCK!",
            x,
            y,
            (255, 235, 120),
            True
        )
    )


# ============================================================
# SCREEN SHAKE
# ============================================================

screen_shake_strength = 0
screen_shake_until = 0


def start_screen_shake(
    strength=8,
    duration=0.25
):

    global screen_shake_strength
    global screen_shake_until

    screen_shake_strength = max(
        screen_shake_strength,
        strength
    )

    screen_shake_until = max(
        screen_shake_until,
        time.time() + duration
    )


def get_screen_shake():

    global screen_shake_strength

    if time.time() >= screen_shake_until:

        screen_shake_strength = 0

        return (
            0,
            0
        )

    return (
        random.randint(
            -screen_shake_strength,
            screen_shake_strength
        ),

        random.randint(
            -screen_shake_strength,
            screen_shake_strength
        )
    )


# ============================================================
# SCREEN FLASH
# ============================================================

screen_flash_color = (
    255,
    255,
    255
)

screen_flash_alpha = 0


def start_screen_flash(
    color=(255, 255, 255),
    alpha=170
):

    global screen_flash_color
    global screen_flash_alpha

    screen_flash_color = color

    screen_flash_alpha = max(
        screen_flash_alpha,
        alpha
    )


def update_screen_flash(dt):

    global screen_flash_alpha

    if screen_flash_alpha > 0:

        screen_flash_alpha -= (
            500 * dt
        )

        screen_flash_alpha = max(
            0,
            screen_flash_alpha
        )


def draw_screen_flash():

    if screen_flash_alpha <= 0:
        return

    flash = pygame.Surface(
        (
            WIDTH,
            HEIGHT
        ),
        pygame.SRCALPHA
    )

    flash.fill(
        (
            screen_flash_color[0],
            screen_flash_color[1],
            screen_flash_color[2],
            int(screen_flash_alpha)
        )
    )

    screen.blit(
        flash,
        (0, 0)
    )


# ============================================================
# CHARACTER ANIMATION STATE
# ============================================================

player_cast_until = 0
enemy_cast_until = 0

player_hit_until = 0
enemy_hit_until = 0

player_heal_until = 0
enemy_heal_until = 0

player_spell_visual = None
enemy_spell_visual = None


def animate_player_cast(
    spell,
    duration=0.45
):

    global player_cast_until
    global player_spell_visual

    player_cast_until = (
        time.time() + duration
    )

    player_spell_visual = spell


def animate_enemy_cast(
    spell,
    duration=0.45
):

    global enemy_cast_until
    global enemy_spell_visual

    enemy_cast_until = (
        time.time() + duration
    )

    enemy_spell_visual = spell


def animate_player_hit(
    duration=0.28
):

    global player_hit_until

    player_hit_until = (
        time.time() + duration
    )


def animate_enemy_hit(
    duration=0.28
):

    global enemy_hit_until

    enemy_hit_until = (
        time.time() + duration
    )


# ============================================================
# IMPACT RINGS
# ============================================================

class ImpactRing:

    def __init__(
        self,
        x,
        y,
        color,
        max_radius=100,
        life=0.45
    ):

        self.x = x
        self.y = y

        self.color = color

        self.radius = 10
        self.max_radius = max_radius

        self.life = life
        self.max_life = life


    def update(self, dt):

        progress = (
            1 -
            self.life /
            self.max_life
        )

        self.radius = (
            10 +
            progress *
            self.max_radius
        )

        self.life -= dt


    def draw(self, target_surface):

        if self.life <= 0:
            return

        ratio = max(
            0,
            self.life /
            self.max_life
        )

        alpha = int(
            220 * ratio
        )

        size = int(
            self.radius * 2 + 20
        )

        ring_surface = pygame.Surface(
            (
                size,
                size
            ),
            pygame.SRCALPHA
        )

        pygame.draw.circle(
            ring_surface,

            (
                self.color[0],
                self.color[1],
                self.color[2],
                alpha
            ),

            (
                size // 2,
                size // 2
            ),

            int(self.radius),

            max(
                2,
                int(8 * ratio)
            )
        )

        target_surface.blit(
            ring_surface,
            (
                int(
                    self.x -
                    size // 2
                ),

                int(
                    self.y -
                    size // 2
                )
            )
        )


impact_rings = []


def create_impact_ring(
    x,
    y,
    color,
    radius=110
):

    impact_rings.append(
        ImpactRing(
            x,
            y,
            color,
            radius
        )
    )


# ============================================================
# CINEMATIC SPELL IMPACT
# ============================================================

def cinematic_impact(
    spell,
    x,
    y,
    ultimate=False
):

    if spell == "FIRE":

        create_explosion(
            x,
            y,
            (255, 80, 20),
            65
        )

        create_fire_embers(
            x,
            y,
            35
        )

        create_impact_ring(
            x,
            y,
            (255, 130, 30),
            125
        )

        start_screen_flash(
            (255, 110, 30),
            80
        )

        start_screen_shake(
            8,
            0.22
        )


    elif spell == "ICE":

        create_ice_shards(
            x,
            y,
            45
        )

        create_impact_ring(
            x,
            y,
            (120, 225, 255),
            120
        )

        start_screen_flash(
            (150, 225, 255),
            90
        )

        start_screen_shake(
            6,
            0.18
        )


    elif spell == "LIGHTNING":

        create_lightning_sparks(
            x,
            y,
            65 if ultimate else 45
        )

        create_impact_ring(
            x,
            y,
            (190, 120, 255),
            155 if ultimate else 125
        )

        start_screen_flash(
            (225, 210, 255),
            230 if ultimate else 150
        )

        start_screen_shake(
            15 if ultimate else 10,
            0.40 if ultimate else 0.25
        )


    elif spell == "WIND":

        create_wind_burst(
            x,
            y,
            45
        )

        create_impact_ring(
            x,
            y,
            (130, 255, 230),
            130
        )

        start_screen_flash(
            (160, 255, 235),
            65
        )

        start_screen_shake(
            5,
            0.18
        )


# ============================================================
# UPDATE ALL VISUAL EFFECTS
# ============================================================

def update_visual_effects(dt):

    # Particles
    for particle in particles[:]:

        particle.update(dt)

        if particle.life <= 0:

            particles.remove(
                particle
            )


    # Floating text
    for floating in floating_texts[:]:

        floating.update(dt)

        if floating.life <= 0:

            floating_texts.remove(
                floating
            )


    # Impact rings
    for ring in impact_rings[:]:

        ring.update(dt)

        if ring.life <= 0:

            impact_rings.remove(
                ring
            )


    update_screen_flash(dt)


# ============================================================
# DRAW ALL VISUAL EFFECTS
# ============================================================

def draw_visual_effects():

    for ring in impact_rings:

        ring.draw(
            screen
        )

    for particle in particles:

        particle.draw(
            screen
        )

    for floating in floating_texts:

        floating.draw(
            screen
        )
        # ============================================================
# GAME STATE
# ============================================================

player_hp = 100
enemy_hp = 100

display_player_hp = 100
display_enemy_hp = 100

player_mana = 100
display_player_mana = 100

score = 0

player_shield = False
enemy_shield = False

player_shield_until = 0
enemy_shield_until = 0

player_weakened = False

game_over = False
winner = None

battle_message = "SHOW A HAND GESTURE TO CAST"
message_until = 0

enemy_rage = False
enemy_final_phase = False


# ============================================================
# COMBO SYSTEM
# ============================================================

combo_count = 0
combo_multiplier = 1.0

# NEW:
# This remembers the highest combo reached in the match.
best_combo = 0

last_attack_spell = None
last_successful_attack_time = 0

# Perfect Shield -> next attack gets bonus damage.
counter_boost = False


# ============================================================
# PLAYER COOLDOWNS
# ============================================================

player_last_spell_time = {
    spell: -999
    for spell in CLASS_NAMES
}


# ============================================================
# AI MEMORY
# ============================================================

player_attack_memory = deque(
    maxlen=6
)


# ============================================================
# AI BATTLE STATE
# ============================================================

enemy_warning = False
enemy_warning_spell = None

enemy_cast_time = 0

enemy_next_action = (
    time.time() + 3
)

enemy_last_spell = None

enemy_combo_spell = None
enemy_combo_time = 0

enemy_ultimate = False

enemy_busy_until = 0


# ============================================================
# GESTURE LATCH
# ============================================================

gesture_latched = False
latched_spell = None
release_count = 0


# ============================================================
# WEBCAM PREDICTION STATE
# ============================================================

predicted_spell = "NONE"
prediction_confidence = 0.0

prediction_history = deque(
    maxlen=STABLE_FRAMES
)

frame_counter = 0

last_timestamp_ms = 0


# ============================================================
# MESSAGE
# ============================================================

def set_message(
    message,
    duration=1.5
):

    global battle_message
    global message_until

    battle_message = message

    message_until = (
        time.time() +
        duration
    )


# ============================================================
# ENEMY PHASE
# ============================================================

def update_enemy_phase():

    global enemy_rage
    global enemy_final_phase

    enemy_rage = (
        enemy_hp <= 35
    )

    enemy_final_phase = (
        enemy_hp <= 20
    )


def get_enemy_phase_name():

    if enemy_final_phase:
        return "FINAL PHASE"

    if enemy_rage:
        return "RAGE"

    return "NORMAL"


# ============================================================
# SPELL COLOURS
# ============================================================

SPELL_COLORS = {

    "FIRE": (
        255,
        90,
        25
    ),

    "ICE": (
        100,
        220,
        255
    ),

    "LIGHTNING": (
        190,
        120,
        255
    ),

    "WIND": (
        110,
        245,
        220
    )
}


# ============================================================
# PROJECTILE
# Uses your PNG spell artwork.
# ============================================================

class Projectile:

    def __init__(
        self,
        spell,
        owner,
        ultimate=False
    ):

        self.spell = spell
        self.owner = owner
        self.ultimate = ultimate

        self.active = True

        self.angle = 0

        self.created_at = (
            time.time()
        )

        # Slight pulsing animation
        self.pulse = random.uniform(
            0,
            math.pi * 2
        )


        # ====================================================
        # START / TARGET POSITION
        # ====================================================

        if owner == "PLAYER":

            self.x = 395
            self.y = 385

            self.target_x = 975

            self.direction = 1

        else:

            self.x = 930
            self.y = 385

            self.target_x = 335

            self.direction = -1


        # ====================================================
        # SPEED
        # ====================================================

        if spell == "LIGHTNING":

            self.speed = (
                900
                if ultimate
                else 780
            )

        elif spell == "WIND":

            self.speed = 520

        elif spell == "ICE":

            self.speed = 570

        else:

            self.speed = 600


        # ====================================================
        # VISUAL SIZE
        # ====================================================

        if spell == "FIRE":

            self.base_width = (
                300
                if ultimate
                else 235
            )

            self.base_height = (
                150
                if ultimate
                else 115
            )


        elif spell == "ICE":

            self.base_width = 245
            self.base_height = 120


        elif spell == "LIGHTNING":

            self.base_width = (
                390
                if ultimate
                else 290
            )

            self.base_height = (
                175
                if ultimate
                else 125
            )


        elif spell == "WIND":

            self.base_width = 270
            self.base_height = 150


        else:

            self.base_width = 220
            self.base_height = 110


    # ========================================================
    # UPDATE
    # ========================================================

    def update(
        self,
        dt
    ):

        self.x += (
            self.speed *
            self.direction *
            dt
        )

        self.angle += (
            110 *
            dt *
            self.direction
        )

        self.pulse += (
            8 *
            dt
        )


        # ----------------------------------------------------
        # Projectile trail particles
        # ----------------------------------------------------

        if random.random() < 0.65:

            color = SPELL_COLORS.get(
                self.spell,
                (255, 255, 255)
            )

            trail_x = (
                self.x -
                self.direction *
                random.randint(
                    20,
                    65
                )
            )

            trail_y = (
                self.y +
                random.randint(
                    -25,
                    25
                )
            )

            if self.spell == "FIRE":

                trail_color = random.choice([
                    (255, 60, 10),
                    (255, 120, 20),
                    (255, 210, 70)
                ])

            elif self.spell == "LIGHTNING":

                trail_color = random.choice([
                    (255, 255, 255),
                    (180, 150, 255),
                    (120, 190, 255)
                ])

            else:

                trail_color = color


            particles.append(
                Particle(
                    trail_x,
                    trail_y,
                    trail_color,

                    -self.direction *
                    random.uniform(
                        20,
                        100
                    ),

                    random.uniform(
                        -35,
                        35
                    ),

                    random.uniform(
                        0.25,
                        0.55
                    ),

                    random.randint(
                        2,
                        6
                    )
                )
            )


        # ----------------------------------------------------
        # HIT TARGET
        # ----------------------------------------------------

        if self.direction == 1:

            if self.x >= self.target_x:

                self.active = False

                projectile_hit(
                    self
                )

        else:

            if self.x <= self.target_x:

                self.active = False

                projectile_hit(
                    self
                )


    # ========================================================
    # DRAW
    # ========================================================

    def draw(
        self,
        target_surface
    ):

        image = SPELL_IMAGES.get(
            self.spell
        )

        pulse_scale = (
            1.0 +
            math.sin(
                self.pulse
            ) * 0.06
        )

        width = int(
            self.base_width *
            pulse_scale
        )

        height = int(
            self.base_height *
            pulse_scale
        )


        # ====================================================
        # FALLBACK
        # If image failed to load.
        # ====================================================

        if image is None:

            color = SPELL_COLORS.get(
                self.spell,
                (255, 255, 255)
            )

            pygame.draw.circle(
                target_surface,
                color,
                (
                    int(self.x),
                    int(self.y)
                ),
                25
            )

            return


        # ====================================================
        # SCALE PNG
        # ====================================================

        spell_surface = (
            pygame.transform.smoothscale(
                image,
                (
                    max(
                        1,
                        width
                    ),

                    max(
                        1,
                        height
                    )
                )
            )
        )


        # ====================================================
        # FLIP FOR ENEMY
        # ====================================================

        if self.direction == -1:

            spell_surface = (
                pygame.transform.flip(
                    spell_surface,
                    True,
                    False
                )
            )


        # ====================================================
        # WIND MOVEMENT
        # ====================================================

        if self.spell == "WIND":

            wind_angle = (
                math.sin(
                    self.pulse
                ) * 4
            )

            spell_surface = (
                pygame.transform.rotate(
                    spell_surface,
                    wind_angle
                )
            )


        # ====================================================
        # ICE MOVEMENT
        # ====================================================

        elif self.spell == "ICE":

            ice_angle = (
                math.sin(
                    self.pulse * 0.7
                ) * 2
            )

            spell_surface = (
                pygame.transform.rotate(
                    spell_surface,
                    ice_angle
                )
            )


        # ====================================================
        # FIRE GLOW
        # ====================================================

        if self.spell == "FIRE":

            glow_circle(
                target_surface,
                (
                    int(self.x),
                    int(self.y)
                ),
                26,
                (
                    255,
                    80,
                    20
                )
            )


        # ====================================================
        # LIGHTNING GLOW
        # ====================================================

        elif self.spell == "LIGHTNING":

            glow_circle(
                target_surface,
                (
                    int(self.x),
                    int(self.y)
                ),
                (
                    32
                    if self.ultimate
                    else 22
                ),
                (
                    180,
                    120,
                    255
                )
            )


        # ====================================================
        # DRAW PNG
        # ====================================================

        rect = (
            spell_surface.get_rect(
                center=(
                    int(self.x),
                    int(self.y)
                )
            )
        )

        target_surface.blit(
            spell_surface,
            rect
        )


        # ====================================================
        # EXTRA LIGHTNING ARCS
        # ====================================================

        if self.spell == "LIGHTNING":

            arc_points = []

            arc_length = (
                170
                if self.ultimate
                else 115
            )

            start_x = (
                self.x -
                self.direction *
                arc_length
            )

            segments = 7

            for i in range(
                segments
            ):

                progress = (
                    i /
                    (
                        segments - 1
                    )
                )

                px = (
                    start_x +
                    self.direction *
                    arc_length *
                    progress
                )

                py = (
                    self.y +
                    random.randint(
                        -18,
                        18
                    )
                )

                arc_points.append(
                    (
                        int(px),
                        int(py)
                    )
                )


            if len(arc_points) >= 2:

                pygame.draw.lines(
                    target_surface,
                    (
                        180,
                        120,
                        255
                    ),
                    False,
                    arc_points,
                    (
                        7
                        if self.ultimate
                        else 4
                    )
                )

                pygame.draw.lines(
                    target_surface,
                    (
                        245,
                        245,
                        255
                    ),
                    False,
                    arc_points,
                    2
                )


# ============================================================
# PROJECTILE LIST
# ============================================================

projectiles = []


# ============================================================
# PLAYER SPELL AVAILABILITY
# ============================================================

def spell_ready(
    spell
):

    elapsed = (
        time.time() -
        player_last_spell_time[
            spell
        ]
    )

    return (
        elapsed >=
        SPELL_COOLDOWN[
            spell
        ]
    )


def cooldown_remaining(
    spell
):

    remaining = (
        SPELL_COOLDOWN[
            spell
        ]
        -
        (
            time.time() -
            player_last_spell_time[
                spell
            ]
        )
    )

    return max(
        0,
        remaining
    )


# ============================================================
# PLAYER COMBO
# ============================================================

def update_player_combo(
    spell
):

    global combo_count
    global combo_multiplier
    global best_combo

    global last_attack_spell
    global last_successful_attack_time


    now = time.time()


    # --------------------------------------------------------
    # Combo expired
    # --------------------------------------------------------

    if (
        now -
        last_successful_attack_time
        > 5.0
    ):

        combo_count = 0
        combo_multiplier = 1.0
        last_attack_spell = None


    # --------------------------------------------------------
    # Different spells build combo
    # --------------------------------------------------------

    if (
        last_attack_spell
        is not None

        and spell !=
        last_attack_spell
    ):

        combo_count += 1

    else:

        combo_count = max(
            1,
            combo_count
        )


    combo_count = min(
        combo_count,
        5
    )


    # --------------------------------------------------------
    # FIX:
    # Remember best combo separately.
    # --------------------------------------------------------

    best_combo = max(
        best_combo,
        combo_count
    )


    combo_multiplier = (
        1.0 +
        (
            combo_count - 1
        ) * 0.08
    )


    last_attack_spell = spell

    last_successful_attack_time = (
        now
    )


# ============================================================
# SPELL CHARGE EFFECT
# ============================================================

def create_cast_charge(
    spell,
    owner
):

    if owner == "PLAYER":

        x = 390
        y = 380

    else:

        x = 925
        y = 380


    color = SPELL_COLORS.get(
        spell,
        (255, 255, 255)
    )


    for _ in range(18):

        angle = random.uniform(
            0,
            math.pi * 2
        )

        distance = random.uniform(
            20,
            70
        )

        px = (
            x +
            math.cos(angle) *
            distance
        )

        py = (
            y +
            math.sin(angle) *
            distance
        )


        # Particle moves inward
        vx = (
            (x - px) *
            random.uniform(
                1.5,
                3.0
            )
        )

        vy = (
            (y - py) *
            random.uniform(
                1.5,
                3.0
            )
        )


        particles.append(
            Particle(
                px,
                py,
                color,
                vx,
                vy,
                random.uniform(
                    0.3,
                    0.6
                ),
                random.randint(
                    2,
                    6
                )
            )
        )


# ============================================================
# HEAL VISUAL
# ============================================================

def show_heal_effect(
    owner
):

    global player_heal_until
    global enemy_heal_until


    if owner == "PLAYER":

        x = 315
        y = 400

        player_heal_until = (
            time.time() +
            1.1
        )

    else:

        x = 1000
        y = 400

        enemy_heal_until = (
            time.time() +
            1.1
        )


    create_heal_particles(
        x,
        y + 70,
        42
    )

    create_impact_ring(
        x,
        y + 60,
        (
            90,
            255,
            130
        ),
        120
    )


# ============================================================
# DRAW HEAL ARTWORK
# ============================================================

def draw_heal_visuals():

    now = time.time()


    # --------------------------------------------------------
    # PLAYER HEAL
    # --------------------------------------------------------

    if (
        now <
        player_heal_until
        and heal_image is not None
    ):

        remaining = (
            player_heal_until -
            now
        )

        progress = (
            1.0 -
            remaining / 1.1
        )

        scale = (
            0.72 +
            progress * 0.30
        )

        alpha = int(
            255 *
            min(
                1.0,
                remaining * 2.5
            )
        )

        draw_glowing_image(
            heal_image,
            (
                315,
                400
            ),
            (
                int(
                    280 * scale
                ),
                int(
                    330 * scale
                )
            ),
            (
                80,
                255,
                130
            ),
            25,
            alpha
        )


    # --------------------------------------------------------
    # ENEMY HEAL
    # --------------------------------------------------------

    if (
        now <
        enemy_heal_until
        and heal_image is not None
    ):

        remaining = (
            enemy_heal_until -
            now
        )

        progress = (
            1.0 -
            remaining / 1.1
        )

        scale = (
            0.72 +
            progress * 0.30
        )

        alpha = int(
            255 *
            min(
                1.0,
                remaining * 2.5
            )
        )

        draw_glowing_image(
            heal_image,
            (
                1000,
                400
            ),
            (
                int(
                    280 * scale
                ),
                int(
                    330 * scale
                )
            ),
            (
                150,
                90,
                255
            ),
            25,
            alpha
        )
        # ============================================================
# ENEMY INTERRUPT
# ============================================================

def try_interrupt_enemy(spell):

    global enemy_warning
    global enemy_warning_spell
    global enemy_next_action
    global enemy_ultimate
    global score

    if not enemy_warning:
        return False

    if spell not in ATTACK_SPELLS:
        return False

    # Enemy HEAL can be interrupted
    if enemy_warning_spell == "HEAL":

        enemy_warning = False
        enemy_warning_spell = None
        enemy_ultimate = False

        enemy_next_action = (
            time.time() + 2.0
        )

        score += 20

        cinematic_impact(
            spell,
            1000,
            390
        )

        add_damage_text(
            20,
            1000,
            300,
            False
        )

        set_message(
            "HEAL INTERRUPTED! +20 SCORE",
            1.4
        )

        return True


    # Ultimate has a smaller interrupt chance
    if (
        enemy_ultimate
        and random.random() < 0.35
    ):

        enemy_warning = False
        enemy_warning_spell = None
        enemy_ultimate = False

        enemy_next_action = (
            time.time() + 1.8
        )

        score += 25

        cinematic_impact(
            spell,
            1000,
            390
        )

        start_screen_shake(
            10,
            0.30
        )

        floating_texts.append(
            FloatingText(
                "ULTIMATE INTERRUPTED!",
                1000,
                290,
                (255, 220, 80),
                True
            )
        )

        set_message(
            "ULTIMATE INTERRUPTED! +25",
            1.4
        )

        return True

    return False


# ============================================================
# PLAYER CAST
# ============================================================

def cast_player_spell(spell):

    global player_hp
    global player_mana

    global player_shield
    global player_shield_until

    global player_last_spell_time

    if game_over:
        return False


    # ========================================================
    # COOLDOWN CHECK
    # ========================================================

    if not spell_ready(spell):

        remaining = cooldown_remaining(
            spell
        )

        set_message(
            f"{spell} COOLDOWN {remaining:.1f}s",
            0.7
        )

        return False


    # ========================================================
    # MANA CHECK
    # ========================================================

    cost = MANA_COST[spell]

    if player_mana < cost:

        set_message(
            f"NOT ENOUGH MANA FOR {spell}",
            0.9
        )

        return False


    # Spend mana
    player_mana -= cost

    player_last_spell_time[spell] = (
        time.time()
    )


    # Character cast animation
    animate_player_cast(
        spell
    )

    create_cast_charge(
        spell,
        "PLAYER"
    )


    # ========================================================
    # INTERRUPT CHECK
    # ========================================================

    interrupted = (
        try_interrupt_enemy(
            spell
        )
    )


    # ========================================================
    # HEAL
    # ========================================================

    if spell == "HEAL":

        old_hp = player_hp

        player_hp = min(
            100,
            player_hp + 20
        )

        healed = (
            player_hp -
            old_hp
        )

        show_heal_effect(
            "PLAYER"
        )

        if healed > 0:

            add_heal_text(
                healed,
                315,
                285
            )

            set_message(
                f"HEAL +{healed} HP"
            )

        else:

            set_message(
                "HP ALREADY FULL",
                0.8
            )

        return True


    # ========================================================
    # SHIELD
    # ========================================================

    if spell == "SHIELD":

        player_shield = True

        player_shield_until = (
            time.time() + 2.8
        )

        create_explosion(
            315,
            390,
            (110, 200, 255),
            28
        )

        create_impact_ring(
            315,
            410,
            (100, 210, 255),
            115
        )

        if (
            enemy_warning
            and enemy_warning_spell == "LIGHTNING"
        ):

            set_message(
                "SHIELD READY — BRACE!"
            )

        else:

            set_message(
                "ARCANE SHIELD ACTIVATED"
            )

        return True


    # ========================================================
    # ATTACK
    # ========================================================

    projectiles.append(
        Projectile(
            spell,
            "PLAYER"
        )
    )

    if not interrupted:

        set_message(
            f"YOU CAST {spell}"
        )

    return True


# ============================================================
# ENEMY CAST
# ============================================================

def cast_enemy_spell(
    spell,
    ultimate=False
):

    global enemy_hp

    global enemy_shield
    global enemy_shield_until

    global enemy_busy_until

    if game_over:
        return


    animate_enemy_cast(
        spell,
        0.50
    )

    create_cast_charge(
        spell,
        "ENEMY"
    )


    # ========================================================
    # HEAL
    # ========================================================

    if spell == "HEAL":

        # Don't waste heal when nearly full
        if enemy_hp >= 90:

            spell = random.choice([
                "FIRE",
                "ICE",
                "WIND"
            ])

        else:

            old_hp = enemy_hp

            heal_amount = (
                25
                if enemy_final_phase
                else 20
            )

            enemy_hp = min(
                100,
                enemy_hp + heal_amount
            )

            actual_heal = (
                enemy_hp -
                old_hp
            )

            show_heal_effect(
                "ENEMY"
            )

            add_heal_text(
                actual_heal,
                1000,
                280
            )

            set_message(
                f"DARK SORCERER HEALS +{actual_heal}",
                1.2
            )

            enemy_busy_until = (
                time.time() + 0.8
            )

            return


    # ========================================================
    # SHIELD
    # ========================================================

    if spell == "SHIELD":

        enemy_shield = True

        enemy_shield_until = (
            time.time()
            +
            (
                4.0
                if enemy_final_phase
                else 3.2
            )
        )

        create_explosion(
            1000,
            390,
            (180, 80, 255),
            32
        )

        create_impact_ring(
            1000,
            410,
            (190, 90, 255),
            120
        )

        set_message(
            "DARK SORCERER RAISES SHIELD"
        )

        enemy_busy_until = (
            time.time() + 0.6
        )

        return


    # ========================================================
    # ATTACK
    # ========================================================

    projectiles.append(
        Projectile(
            spell,
            "ENEMY",
            ultimate
        )
    )

    enemy_busy_until = (
        time.time() + 1.0
    )

    if ultimate:

        start_screen_flash(
            (160, 100, 255),
            80
        )

        set_message(
            "ULTIMATE LIGHTNING RELEASED!"
        )

    else:

        set_message(
            f"DARK SORCERER CASTS {spell}"
        )


# ============================================================
# PROJECTILE HIT
# ============================================================

def projectile_hit(projectile):

    global player_hp
    global enemy_hp

    global player_shield
    global enemy_shield

    global player_weakened

    global score
    global counter_boost

    spell = projectile.spell


    # ========================================================
    # PLAYER ATTACK -> ENEMY
    # ========================================================

    if projectile.owner == "PLAYER":

        # ----------------------------------------------------
        # AI ADAPTIVE MEMORY
        # ----------------------------------------------------

        memory_block_chance = 0

        if len(player_attack_memory) >= 3:

            counts = Counter(
                player_attack_memory
            )

            most_common_spell, amount = (
                counts.most_common(1)[0]
            )

            if (
                spell == most_common_spell
                and amount >= 3
            ):

                memory_block_chance = 0.18


        # ----------------------------------------------------
        # AI REACTIVE SHIELD
        # ----------------------------------------------------

        reactive_chance = (
            0.04 +
            memory_block_chance * 0.65
        )

        if enemy_rage:
            reactive_chance += 0.03

        if enemy_final_phase:
            reactive_chance += 0.04

        reactive_chance = min(
            0.22,
            reactive_chance
        )


        if (
            not enemy_shield
            and enemy_hp <= 70
            and random.random() < reactive_chance
        ):

            enemy_shield = True

            create_explosion(
                1000,
                390,
                (190, 70, 255),
                35
            )

            create_impact_ring(
                1000,
                400,
                (210, 100, 255),
                125
            )

            set_message(
                "AI READ YOUR PATTERN — SHIELD!",
                1.0
            )


        # ----------------------------------------------------
        # ENEMY BLOCK
        # ----------------------------------------------------

        if enemy_shield:

            enemy_shield = False

            create_explosion(
                1000,
                390,
                (200, 100, 255),
                65
            )

            create_impact_ring(
                1000,
                400,
                (220, 130, 255),
                145
            )

            start_screen_flash(
                (190, 120, 255),
                90
            )

            start_screen_shake(
                6,
                0.18
            )

            add_block_text(
                1000,
                290
            )

            set_message(
                "ENEMY BLOCKED YOUR ATTACK!"
            )

            player_attack_memory.append(
                spell
            )

            return


        # ----------------------------------------------------
        # BASE DAMAGE
        # ----------------------------------------------------

        damage = PLAYER_DAMAGE.get(
            spell,
            15
        )


        # ----------------------------------------------------
        # COMBO
        # ----------------------------------------------------

        update_player_combo(
            spell
        )

        damage = int(
            damage *
            combo_multiplier
        )


        # ----------------------------------------------------
        # PERFECT BLOCK COUNTER BONUS
        # ----------------------------------------------------

        if counter_boost:

            damage = int(
                damage * 1.25
            )

            counter_boost = False

            floating_texts.append(
                FloatingText(
                    "COUNTER +25%",
                    1000,
                    260,
                    (255, 225, 80),
                    True
                )
            )


        # ----------------------------------------------------
        # CRITICAL HIT
        # ----------------------------------------------------

        critical = (
            random.random() < 0.10
        )

        if critical:

            damage = int(
                damage * 1.5
            )


        # ----------------------------------------------------
        # APPLY DAMAGE
        # ----------------------------------------------------

        enemy_hp -= damage

        enemy_hp = max(
            0,
            enemy_hp
        )

        score += (
            10 +
            combo_count * 2
        )

        player_attack_memory.append(
            spell
        )


        # ----------------------------------------------------
        # CINEMATIC IMPACT
        # ----------------------------------------------------

        cinematic_impact(
            spell,
            1000,
            390
        )

        animate_enemy_hit()

        add_damage_text(
            damage,
            1000,
            285,
            critical
        )


        # ----------------------------------------------------
        # MESSAGE
        # ----------------------------------------------------

        if critical:

            set_message(
                f"CRITICAL {spell}! -{damage} HP",
                1.2
            )

        elif combo_count >= 2:

            set_message(
                f"{spell} HIT! -{damage} | "
                f"{combo_count}x COMBO",
                1.1
            )

        else:

            set_message(
                f"{spell} HIT! -{damage} ENEMY HP"
            )


    # ========================================================
    # ENEMY ATTACK -> PLAYER
    # ========================================================

    else:

        # ----------------------------------------------------
        # PLAYER SHIELD
        # ----------------------------------------------------

        if player_shield:

            player_shield = False

            counter_boost = True

            score += (
                25
                if projectile.ultimate
                else 15
            )

            create_explosion(
                315,
                390,
                (100, 210, 255),
                75
            )

            create_impact_ring(
                315,
                400,
                (150, 225, 255),
                150
            )

            start_screen_flash(
                (180, 230, 255),
                120
            )

            start_screen_shake(
                8,
                0.22
            )

            add_block_text(
                315,
                280
            )


            if projectile.ultimate:

                set_message(
                    "ULTIMATE BLOCKED! COUNTER READY!",
                    1.5
                )

            else:

                set_message(
                    "PERFECT BLOCK! NEXT ATTACK +25%",
                    1.3
                )

            return


        # ----------------------------------------------------
        # DAMAGE
        # ----------------------------------------------------

        if projectile.ultimate:

            damage = 40

        else:

            damage = AI_DAMAGE.get(
                spell,
                15
            )


        # ----------------------------------------------------
        # ICE DEBUFF
        # ----------------------------------------------------

        if player_weakened:

            damage += 7
            player_weakened = False


        # ----------------------------------------------------
        # AI CRITICAL
        # ----------------------------------------------------

        ai_critical_chance = 0.06

        if enemy_rage:
            ai_critical_chance = 0.09

        if enemy_final_phase:
            ai_critical_chance = 0.12


        critical = (
            random.random() <
            ai_critical_chance
        )

        if critical:

            damage = int(
                damage * 1.35
            )


        # ----------------------------------------------------
        # APPLY DAMAGE
        # ----------------------------------------------------

        player_hp -= damage

        player_hp = max(
            0,
            player_hp
        )


        # Enemy ICE weakens player for next hit
        if spell == "ICE":

            player_weakened = True


        # ----------------------------------------------------
        # CINEMATIC IMPACT
        # ----------------------------------------------------

        cinematic_impact(
            spell,
            315,
            390,
            projectile.ultimate
        )

        animate_player_hit()

        add_damage_text(
            damage,
            315,
            280,
            critical
        )


        # ----------------------------------------------------
        # MESSAGE
        # ----------------------------------------------------

        if projectile.ultimate:

            set_message(
                f"ULTIMATE HIT! -{damage} HP",
                1.4
            )

        elif critical:

            set_message(
                f"ENEMY CRITICAL! -{damage} HP",
                1.2
            )

        else:

            set_message(
                f"YOU TOOK {damage} DAMAGE!"
            )


# ============================================================
# AI DECISION MAKING
# ============================================================

def predict_player_attack():

    """Predict the player's most likely next attack from recent hits.

    Only attacks that have actually reached the enemy are remembered.
    Newer attacks carry more weight, so the AI adapts when the player
    changes strategy instead of relying on the entire match history.
    """

    if len(player_attack_memory) < 3:
        return None, 0.0

    weighted_scores = {}
    total_weight = 0

    for index, spell in enumerate(player_attack_memory):
        weight = index + 1
        weighted_scores[spell] = (
            weighted_scores.get(spell, 0) + weight
        )
        total_weight += weight

    predicted_spell = max(
        weighted_scores,
        key=weighted_scores.get
    )

    confidence = (
        weighted_scores[predicted_spell] / total_weight
    )

    return predicted_spell, confidence


def choose_enemy_spell():

    update_enemy_phase()

    predicted_spell, prediction_confidence = (
        predict_player_attack()
    )

    # ========================================================
    # SMART SURVIVAL DECISIONS
    # ========================================================

    # Heal when badly injured, but not every time HP drops.
    if enemy_hp <= 25 and random.random() < 0.72:
        return "HEAL"

    if enemy_hp <= 45 and random.random() < 0.48:
        return "HEAL"

    # If the player repeats a recognisable attack pattern, prepare
    # a shield BEFORE the next projectile arrives.
    if (
        not enemy_shield
        and enemy_hp <= 72
        and predicted_spell is not None
        and prediction_confidence >= 0.48
    ):
        shield_chance = 0.42

        if enemy_rage:
            shield_chance += 0.08

        if enemy_final_phase:
            shield_chance += 0.10

        if random.random() < shield_chance:
            return "SHIELD"

    # ========================================================
    # ATTACK STYLE BY PHASE
    # ========================================================

    if enemy_final_phase:
        choices = [
            "LIGHTNING", "LIGHTNING", "LIGHTNING",
            "FIRE", "FIRE", "ICE", "WIND", "SHIELD"
        ]

    elif enemy_rage:
        choices = [
            "LIGHTNING", "LIGHTNING",
            "FIRE", "FIRE", "ICE", "WIND", "SHIELD"
        ]

    else:
        choices = [
            "FIRE", "FIRE", "ICE",
            "LIGHTNING", "WIND", "SHIELD"
        ]

    # Adapt the attack mix to the player's recent pattern.
    # The AI avoids blindly copying the player's favourite spell.
    if predicted_spell in choices and prediction_confidence >= 0.55:
        adjusted = [spell for spell in choices if spell != predicted_spell]
        if adjusted:
            choices = adjusted

    # Do not repeat the same enemy move too often.
    if (
        enemy_last_spell in choices
        and len(choices) > 1
        and random.random() < 0.72
    ):
        choices = [
            spell for spell in choices
            if spell != enemy_last_spell
        ]

    return random.choice(choices)


# ============================================================
# AI SPEED
# ============================================================

def get_enemy_delay():

    if enemy_final_phase:

        return random.uniform(
            1.35,
            2.0
        )


    if enemy_rage:

        return random.uniform(
            1.65,
            2.4
        )


    if player_hp <= 30:

        return random.uniform(
            1.8,
            2.5
        )


    return random.uniform(
        2.2,
        3.3
    )


# ============================================================
# AI ULTIMATE DECISION
# ============================================================

def should_use_ultimate():

    # Never immediately at the beginning
    if enemy_hp > 70:
        return False

    chance = 0.08

    if enemy_rage:
        chance = 0.16

    if enemy_final_phase:
        chance = 0.27

    return (
        random.random() <
        chance
    )


# ============================================================
# AI UPDATE
# ============================================================

def update_ai():

    global enemy_next_action

    global enemy_warning
    global enemy_warning_spell

    global enemy_cast_time

    global enemy_last_spell

    global enemy_combo_spell
    global enemy_combo_time

    global enemy_ultimate


    if game_over:
        return


    update_enemy_phase()

    now = time.time()


    # Don't start another attack while busy
    if now < enemy_busy_until:
        return


    # ========================================================
    # AI COMBO FOLLOW-UP
    # ========================================================

    if (
        enemy_combo_spell is not None
        and now >= enemy_combo_time
        and not enemy_warning
    ):

        enemy_warning_spell = (
            enemy_combo_spell
        )

        enemy_combo_spell = None

        enemy_warning = True
        enemy_ultimate = False

        enemy_cast_time = (
            now + 0.70
        )

        create_cast_charge(
            enemy_warning_spell,
            "ENEMY"
        )

        set_message(
            f"COMBO: {enemy_warning_spell}!",
            0.7
        )

        return


    # ========================================================
    # PREPARE NEW ATTACK
    # ========================================================

    if (
        not enemy_warning
        and now >= enemy_next_action
    ):

        # ----------------------------------------------------
        # ULTIMATE LIGHTNING
        # ----------------------------------------------------

        if should_use_ultimate():

            enemy_warning_spell = (
                "LIGHTNING"
            )

            enemy_ultimate = True
            enemy_warning = True

            # Gives player time to Shield
            enemy_cast_time = (
                now + 1.65
            )

            create_cast_charge(
                "LIGHTNING",
                "ENEMY"
            )

            start_screen_flash(
                (120, 70, 180),
                45
            )

            set_message(
                "ULTIMATE LIGHTNING — SHIELD NOW!",
                1.65
            )

            return


        # ----------------------------------------------------
        # NORMAL AI DECISION
        # ----------------------------------------------------

        spell = choose_enemy_spell()

        enemy_warning_spell = spell

        enemy_warning = True
        enemy_ultimate = False


        if spell == "LIGHTNING":

            enemy_cast_time = (
                now + 1.25
            )


        elif spell == "HEAL":

            # Gives player time to interrupt.
            enemy_cast_time = (
                now + 1.50
            )


        elif spell == "SHIELD":

            enemy_cast_time = (
                now + 0.60
            )


        else:

            enemy_cast_time = (
                now + 0.90
            )


        create_cast_charge(
            spell,
            "ENEMY"
        )


        if spell == "HEAL":

            set_message(
                "ENEMY CHARGING HEAL — ATTACK NOW!",
                1.5
            )

        elif spell == "SHIELD":

            predicted_spell, prediction_confidence = (
                predict_player_attack()
            )

            if (
                predicted_spell is not None
                and prediction_confidence >= 0.48
            ):
                set_message(
                    f"DARK SORCERER READS YOUR {predicted_spell} PATTERN!",
                    enemy_cast_time - now
                )
            else:
                set_message(
                    "ENEMY PREPARING SHIELD...",
                    enemy_cast_time - now
                )

        else:

            set_message(
                f"ENEMY PREPARING {spell}...",
                enemy_cast_time - now
            )


    # ========================================================
    # RELEASE ATTACK
    # ========================================================

    if (
        enemy_warning
        and now >= enemy_cast_time
    ):

        spell = enemy_warning_spell
        was_ultimate = enemy_ultimate


        cast_enemy_spell(
            spell,
            was_ultimate
        )


        enemy_last_spell = spell

        enemy_warning = False
        enemy_warning_spell = None
        enemy_ultimate = False


        # ====================================================
        # ICE -> LIGHTNING COMBO
        # ====================================================

        if (
            spell == "ICE"
            and random.random()
            <
            (
                0.65
                if enemy_rage
                else 0.45
            )
        ):

            enemy_combo_spell = (
                "LIGHTNING"
            )

            enemy_combo_time = (
                now + 1.0
            )


        # ====================================================
        # FINAL PHASE FIRE -> WIND COMBO
        # ====================================================

        elif (
            spell == "FIRE"
            and enemy_final_phase
            and random.random() < 0.50
        ):

            enemy_combo_spell = (
                "WIND"
            )

            enemy_combo_time = (
                now + 0.85
            )


        enemy_next_action = (
            now +
            get_enemy_delay()
        )
        # ============================================================
# CHARACTER POSITIONS
# ============================================================

PLAYER_X = 315
PLAYER_Y = 405

ENEMY_X = 1000
ENEMY_Y = 405


# ============================================================
# BACKGROUND
# ============================================================

def draw_background():

    # --------------------------------------------------------
    # Use generated Dark Arcane Arena artwork
    # --------------------------------------------------------

    if arena_image is not None:

        screen.blit(
            arena_image,
            (0, 0)
        )

    # --------------------------------------------------------
    # Fallback if arena.png cannot load
    # --------------------------------------------------------

    else:

        screen.fill(
            (8, 7, 20)
        )

        pygame.draw.rect(
            screen,
            (20, 16, 35),
            (
                0,
                430,
                WIDTH,
                HEIGHT - 430
            )
        )


    # --------------------------------------------------------
    # Dark cinematic overlay
    # Makes HUD and magic stand out
    # --------------------------------------------------------

    darkness = pygame.Surface(
        (WIDTH, HEIGHT),
        pygame.SRCALPHA
    )

    darkness.fill(
        (10, 5, 25, 28)
    )

    screen.blit(
        darkness,
        (0, 0)
    )


    # --------------------------------------------------------
    # Subtle magical mist
    # --------------------------------------------------------

    now = time.time()

    mist_surface = pygame.Surface(
        (WIDTH, HEIGHT),
        pygame.SRCALPHA
    )

    for i in range(5):

        mist_x = (
            (
                now * (12 + i * 3)
                + i * 260
            )
            % 1500
            - 100
        )

        mist_y = (
            470 +
            math.sin(
                now * 0.5 + i
            ) * 25
        )

        pygame.draw.ellipse(
            mist_surface,
            (
                100,
                80,
                160,
                12
            ),
            (
                int(mist_x),
                int(mist_y),
                300,
                75
            )
        )

    screen.blit(
        mist_surface,
        (0, 0)
    )


# ============================================================
# CHARACTER SHADOW
# ============================================================

def draw_character_shadow(
    x,
    y,
    width=160
):

    shadow_surface = pygame.Surface(
        (
            width + 40,
            60
        ),
        pygame.SRCALPHA
    )

    pygame.draw.ellipse(
        shadow_surface,
        (
            0,
            0,
            0,
            100
        ),
        (
            20,
            10,
            width,
            35
        )
    )

    screen.blit(
        shadow_surface,
        (
            int(
                x -
                shadow_surface.get_width() / 2
            ),
            int(y + 100)
        )
    )


# ============================================================
# PLAYER CHARACTER
# ============================================================

def draw_player():

    now = time.time()

    # --------------------------------------------------------
    # Idle breathing / floating
    # --------------------------------------------------------

    idle_y = (
        math.sin(
            now * 2.2
        ) * 4
    )

    breathing = (
        1.0 +
        math.sin(
            now * 2.0
        ) * 0.012
    )


    x = PLAYER_X
    y = PLAYER_Y + idle_y


    # --------------------------------------------------------
    # Casting movement
    # Mage moves slightly toward battle
    # --------------------------------------------------------

    if now < player_cast_until:

        cast_progress = (
            player_cast_until -
            now
        )

        x += (
            12 +
            math.sin(
                now * 25
            ) * 3
        )

        y -= 4


    # --------------------------------------------------------
    # Hit recoil
    # --------------------------------------------------------

    if now < player_hit_until:

        x -= (
            18 +
            abs(
                math.sin(
                    now * 40
                ) * 8
            )
        )


    # --------------------------------------------------------
    # Shadow
    # --------------------------------------------------------

    draw_character_shadow(
        x,
        PLAYER_Y,
        150
    )


    # --------------------------------------------------------
    # Player blue aura
    # --------------------------------------------------------

    aura_pulse = (
        28 +
        int(
            math.sin(
                now * 4
            ) * 5
        )
    )

    glow_circle(
        screen,
        (
            int(x),
            int(y + 15)
        ),
        aura_pulse,
        (
            50,
            120,
            255
        )
    )


    # --------------------------------------------------------
    # Casting aura
    # --------------------------------------------------------

    if now < player_cast_until:

        glow_circle(
            screen,
            (
                int(x + 50),
                int(y)
            ),
            24,
            (
                100,
                190,
                255
            )
        )


    # --------------------------------------------------------
    # Draw actual player artwork
    # --------------------------------------------------------

    if player_mage_image is not None:

        base_width = int(
            245 * breathing
        )

        base_height = int(
            330 * breathing
        )

        mage = pygame.transform.smoothscale(
            player_mage_image,
            (
                base_width,
                base_height
            )
        )


        # Flash white/red slightly when hit
        if now < player_hit_until:

            mage = mage.copy()

            hit_overlay = pygame.Surface(
                mage.get_size(),
                pygame.SRCALPHA
            )

            hit_overlay.fill(
                (
                    255,
                    90,
                    90,
                    70
                )
            )

            mage.blit(
                hit_overlay,
                (0, 0),
                special_flags=pygame.BLEND_RGBA_ADD
            )


        mage_rect = mage.get_rect(
            center=(
                int(x),
                int(y)
            )
        )

        screen.blit(
            mage,
            mage_rect
        )


    # --------------------------------------------------------
    # Fallback character
    # --------------------------------------------------------

    else:

        pygame.draw.circle(
            screen,
            (
                50,
                110,
                220
            ),
            (
                int(x),
                int(y)
            ),
            55
        )


# ============================================================
# ENEMY CHARACTER
# ============================================================

def draw_enemy():

    now = time.time()


    # --------------------------------------------------------
    # Idle floating
    # --------------------------------------------------------

    idle_y = (
        math.sin(
            now * 2.0 + 1.5
        ) * 5
    )

    breathing = (
        1.0 +
        math.sin(
            now * 2.4
        ) * 0.014
    )


    x = ENEMY_X
    y = ENEMY_Y + idle_y


    # --------------------------------------------------------
    # Casting movement
    # --------------------------------------------------------

    if now < enemy_cast_until:

        x -= (
            13 +
            math.sin(
                now * 24
            ) * 3
        )

        y -= 4


    # --------------------------------------------------------
    # Hit recoil
    # --------------------------------------------------------

    if now < enemy_hit_until:

        x += (
            20 +
            abs(
                math.sin(
                    now * 40
                ) * 9
            )
        )


    # --------------------------------------------------------
    # Shadow
    # --------------------------------------------------------

    draw_character_shadow(
        x,
        ENEMY_Y,
        165
    )


    # ========================================================
    # NORMAL AURA
    # ========================================================

    if not enemy_rage:

        aura_radius = (
            30 +
            int(
                math.sin(
                    now * 4
                ) * 4
            )
        )

        aura_color = (
            125,
            45,
            220
        )


    # ========================================================
    # RAGE AURA
    # ========================================================

    elif (
        enemy_rage
        and not enemy_final_phase
    ):

        aura_radius = (
            44 +
            int(
                math.sin(
                    now * 8
                ) * 8
            )
        )

        aura_color = (
            220,
            40,
            120
        )


        # Rage particles
        if random.random() < 0.45:

            particles.append(
                Particle(
                    x +
                    random.randint(
                        -60,
                        60
                    ),

                    y +
                    random.randint(
                        -100,
                        80
                    ),

                    random.choice([
                        (220, 40, 130),
                        (160, 50, 255),
                        (255, 70, 100)
                    ]),

                    random.uniform(
                        -15,
                        15
                    ),

                    random.uniform(
                        -90,
                        -30
                    ),

                    random.uniform(
                        0.4,
                        0.9
                    ),

                    random.randint(
                        3,
                        7
                    )
                )
            )


    # ========================================================
    # FINAL PHASE AURA
    # ========================================================

    else:

        aura_radius = (
            58 +
            int(
                math.sin(
                    now * 11
                ) * 11
            )
        )

        aura_color = (
            255,
            35,
            90
        )


        # More violent final-phase particles
        if random.random() < 0.75:

            particles.append(
                Particle(
                    x +
                    random.randint(
                        -75,
                        75
                    ),

                    y +
                    random.randint(
                        -120,
                        100
                    ),

                    random.choice([
                        (255, 40, 80),
                        (230, 60, 255),
                        (255, 120, 40)
                    ]),

                    random.uniform(
                        -30,
                        30
                    ),

                    random.uniform(
                        -130,
                        -40
                    ),

                    random.uniform(
                        0.45,
                        1.0
                    ),

                    random.randint(
                        3,
                        8
                    )
                )
            )


    glow_circle(
        screen,
        (
            int(x),
            int(y + 10)
        ),
        aura_radius,
        aura_color
    )


    # --------------------------------------------------------
    # Enemy casting glow
    # --------------------------------------------------------

    if now < enemy_cast_until:

        glow_circle(
            screen,
            (
                int(x - 55),
                int(y)
            ),
            28,
            (
                190,
                80,
                255
            )
        )


    # --------------------------------------------------------
    # Draw actual Dark Sorcerer artwork
    # --------------------------------------------------------

    if dark_sorcerer_image is not None:

        base_width = int(
            260 * breathing
        )

        base_height = int(
            345 * breathing
        )

        mage = pygame.transform.smoothscale(
            dark_sorcerer_image,
            (
                base_width,
                base_height
            )
        )
        mage = pygame.transform.flip(
    mage,
    True,
    False
)

        # ----------------------------------------------------
        # Hit flash
        # ----------------------------------------------------

        if now < enemy_hit_until:

            mage = mage.copy()

            hit_overlay = pygame.Surface(
                mage.get_size(),
                pygame.SRCALPHA
            )

            hit_overlay.fill(
                (
                    255,
                    80,
                    110,
                    90
                )
            )

            mage.blit(
                hit_overlay,
                (0, 0),
                special_flags=pygame.BLEND_RGBA_ADD
            )


        # ----------------------------------------------------
        # Final phase extra red tint
        # ----------------------------------------------------

        if enemy_final_phase:

            mage = mage.copy()

            rage_overlay = pygame.Surface(
                mage.get_size(),
                pygame.SRCALPHA
            )

            rage_overlay.fill(
                (
                    80,
                    0,
                    25,
                    25
                )
            )

            mage.blit(
                rage_overlay,
                (0, 0),
                special_flags=pygame.BLEND_RGBA_ADD
            )


        mage_rect = mage.get_rect(
            center=(
                int(x),
                int(y)
            )
        )

        screen.blit(
            mage,
            mage_rect
        )


    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    else:

        pygame.draw.circle(
            screen,
            (
                140,
                40,
                200
            ),
            (
                int(x),
                int(y)
            ),
            60
        )


# ============================================================
# ENEMY WARNING / CHARGING EFFECT
# ============================================================

def draw_enemy_warning():

    if not enemy_warning:
        return

    now = time.time()

    pulse = (
        1.0 +
        math.sin(
            now * 12
        ) * 0.10
    )


    # --------------------------------------------------------
    # Ultimate warning
    # --------------------------------------------------------

    if enemy_ultimate:

        color = (
            255,
            80,
            100
        )

        radius = int(
            75 * pulse
        )

    else:

        color = (
            190,
            90,
            255
        )

        radius = int(
            50 * pulse
        )


    glow_circle(
        screen,
        (
            ENEMY_X,
            ENEMY_Y - 20
        ),
        radius,
        color
    )


    # --------------------------------------------------------
    # Warning text above enemy
    # --------------------------------------------------------

    if enemy_ultimate:

        warning_text = (
            "ULTIMATE CHARGING!"
        )

        warning_color = (
            255,
            90,
            90
        )

    elif enemy_warning_spell == "HEAL":

        warning_text = (
            "CHARGING HEAL!"
        )

        warning_color = (
            100,
            255,
            140
        )

    else:

        warning_text = (
            f"CASTING {enemy_warning_spell}"
        )

        warning_color = (
            230,
            170,
            255
        )


    text_surface = font_medium.render(
        warning_text,
        True,
        warning_color
    )

    shadow = font_medium.render(
        warning_text,
        True,
        (0, 0, 0)
    )


    rect = text_surface.get_rect(
        center=(
            ENEMY_X,
            205
        )
    )

    shadow_rect = shadow.get_rect(
        center=(
            ENEMY_X + 2,
            207
        )
    )

    screen.blit(
        shadow,
        shadow_rect
    )

    screen.blit(
        text_surface,
        rect
    )


# ============================================================
# SHIELD ARTWORK
# ============================================================

def draw_shields():

    now = time.time()


    # ========================================================
    # PLAYER SHIELD
    # ========================================================

    if player_shield:

        pulse = (
            1.0 +
            math.sin(
                now * 8
            ) * 0.07
        )


        # ----------------------------------------------------
        # Use generated Shield PNG
        # ----------------------------------------------------

        if shield_image is not None:

            width = int(
                315 * pulse
            )

            height = int(
                380 * pulse
            )

            shield = pygame.transform.smoothscale(
                shield_image,
                (
                    width,
                    height
                )
            )

            shield = shield.copy()

            shield.set_alpha(
                185
            )

            rect = shield.get_rect(
                center=(
                    PLAYER_X,
                    PLAYER_Y
                )
            )

            screen.blit(
                shield,
                rect
            )


        # ----------------------------------------------------
        # Extra animated barrier rings
        # ----------------------------------------------------

        shield_surface = pygame.Surface(
            (
                260,
                360
            ),
            pygame.SRCALPHA
        )

        pygame.draw.ellipse(
            shield_surface,
            (
                100,
                210,
                255,
                100
            ),
            (
                20,
                15,
                220,
                320
            ),
            5
        )

        pygame.draw.ellipse(
            shield_surface,
            (
                220,
                250,
                255,
                130
            ),
            (
                35,
                30,
                190,
                290
            ),
            2
        )

        screen.blit(
            shield_surface,
            (
                PLAYER_X - 130,
                PLAYER_Y - 180
            )
        )


    # ========================================================
    # ENEMY SHIELD
    # ========================================================

    if enemy_shield:

        pulse = (
            1.0 +
            math.sin(
                now * 8
            ) * 0.07
        )


        if shield_image is not None:

            width = int(
                315 * pulse
            )

            height = int(
                380 * pulse
            )

            shield = pygame.transform.smoothscale(
                shield_image,
                (
                    width,
                    height
                )
            )

            shield = pygame.transform.flip(
                shield,
                True,
                False
            )

            shield = shield.copy()

            # Purple tint for enemy shield
            tint = pygame.Surface(
                shield.get_size(),
                pygame.SRCALPHA
            )

            tint.fill(
                (
                    70,
                    0,
                    100,
                    55
                )
            )

            shield.blit(
                tint,
                (0, 0),
                special_flags=pygame.BLEND_RGBA_ADD
            )

            shield.set_alpha(
                180
            )

            rect = shield.get_rect(
                center=(
                    ENEMY_X,
                    ENEMY_Y
                )
            )

            screen.blit(
                shield,
                rect
            )


        shield_surface = pygame.Surface(
            (
                260,
                360
            ),
            pygame.SRCALPHA
        )

        pygame.draw.ellipse(
            shield_surface,
            (
                190,
                80,
                255,
                100
            ),
            (
                20,
                15,
                220,
                320
            ),
            5
        )

        pygame.draw.ellipse(
            shield_surface,
            (
                235,
                180,
                255,
                130
            ),
            (
                35,
                30,
                190,
                290
            ),
            2
        )

        screen.blit(
            shield_surface,
            (
                ENEMY_X - 130,
                ENEMY_Y - 180
            )
        )


# ============================================================
# PHASE LABEL
# ============================================================

def draw_enemy_phase():

    phase = get_enemy_phase_name()


    if phase == "FINAL PHASE":

        color = (
            255,
            70,
            90
        )

        label = (
            "DARK SORCERER — FINAL PHASE"
        )


    elif phase == "RAGE":

        color = (
            255,
            100,
            160
        )

        label = (
            "DARK SORCERER — RAGE"
        )


    else:

        color = (
            200,
            150,
            255
        )

        label = (
            "DARK SORCERER"
        )


    draw_text(
        label,
        font_small,
        color,
        ENEMY_X,
        90,
        True
    )
    # ============================================================
# HUD PANEL
# ============================================================

def draw_panel(
    rect,
    alpha=170,
    border_color=(120, 90, 180)
):

    panel = pygame.Surface(
        (rect.width, rect.height),
        pygame.SRCALPHA
    )

    pygame.draw.rect(
        panel,
        (8, 8, 20, alpha),
        panel.get_rect(),
        border_radius=12
    )

    pygame.draw.rect(
        panel,
        (*border_color, 170),
        panel.get_rect(),
        2,
        border_radius=12
    )

    screen.blit(
        panel,
        rect.topleft
    )


# ============================================================
# HP BAR
# ============================================================

def draw_hp_bar(
    x,
    y,
    width,
    hp,
    name,
    enemy=False
):

    hp = clamp(
        hp,
        0,
        100
    )

    height = 24

    # Character name
    name_color = (
        (220, 170, 255)
        if enemy
        else (160, 215, 255)
    )

    draw_text(
        name,
        font_small,
        name_color,
        x,
        y - 23
    )

    # Dark background
    pygame.draw.rect(
        screen,
        (12, 10, 20),
        (
            x,
            y,
            width,
            height
        ),
        border_radius=8
    )

    # HP fill colour
    if hp > 60:

        hp_color = (
            (180, 70, 255)
            if enemy
            else (70, 210, 120)
        )

    elif hp > 30:

        hp_color = (
            255,
            175,
            50
        )

    else:

        hp_color = (
            255,
            65,
            75
        )

    fill_width = int(
        width *
        hp /
        100
    )

    if fill_width > 0:

        pygame.draw.rect(
            screen,
            hp_color,
            (
                x,
                y,
                fill_width,
                height
            ),
            border_radius=8
        )

    # Shine
    if fill_width > 8:

        pygame.draw.line(
            screen,
            (
                min(
                    255,
                    hp_color[0] + 50
                ),
                min(
                    255,
                    hp_color[1] + 50
                ),
                min(
                    255,
                    hp_color[2] + 50
                )
            ),
            (
                x + 6,
                y + 5
            ),
            (
                x + fill_width - 5,
                y + 5
            ),
            2
        )

    # Border
    pygame.draw.rect(
        screen,
        (220, 220, 240),
        (
            x,
            y,
            width,
            height
        ),
        2,
        border_radius=8
    )

    # HP text
    draw_text(
        f"{int(hp)}/100",
        font_small,
        (255, 255, 255),
        x + width // 2,
        y + height // 2,
        True
    )


# ============================================================
# MANA BAR
# ============================================================

def draw_mana_bar(
    x,
    y,
    width,
    mana
):

    mana = clamp(
        mana,
        0,
        MAX_MANA
    )

    height = 17

    pygame.draw.rect(
        screen,
        (10, 10, 25),
        (
            x,
            y,
            width,
            height
        ),
        border_radius=7
    )

    fill_width = int(
        width *
        mana /
        MAX_MANA
    )

    if fill_width > 0:

        pygame.draw.rect(
            screen,
            (55, 125, 255),
            (
                x,
                y,
                fill_width,
                height
            ),
            border_radius=7
        )

    pygame.draw.rect(
        screen,
        (130, 190, 255),
        (
            x,
            y,
            width,
            height
        ),
        2,
        border_radius=7
    )

    draw_text(
        f"MANA {int(mana)}/{MAX_MANA}",
        font_tiny,
        (220, 235, 255),
        x + width // 2,
        y + height // 2,
        True
    )


# ============================================================
# TOP HUD
# ============================================================

def draw_top_hud():

    # Player panel
    draw_panel(
        pygame.Rect(
            28,
            28,
            365,
            105
        ),
        160,
        (70, 140, 230)
    )

    # Enemy panel
    draw_panel(
        pygame.Rect(
            887,
            28,
            365,
            105
        ),
        160,
        (170, 70, 220)
    )


    # Player HP
    draw_hp_bar(
        48,
        66,
        325,
        display_player_hp,
        "ARCANE MAGE"
    )


    # Player mana
    draw_mana_bar(
        48,
        103,
        325,
        display_player_mana
    )


    # Enemy HP
    draw_hp_bar(
        907,
        66,
        325,
        display_enemy_hp,
        "DARK SORCERER",
        True
    )


# ============================================================
# TITLE
# ============================================================

def draw_game_title():

    title = font_title.render(
        "SPELLVISION",
        True,
        (235, 225, 255)
    )

    shadow = font_title.render(
        "SPELLVISION",
        True,
        (25, 5, 45)
    )

    rect = title.get_rect(
        center=(
            WIDTH // 2,
            38
        )
    )

    shadow_rect = shadow.get_rect(
        center=(
            WIDTH // 2 + 3,
            41
        )
    )

    screen.blit(
        shadow,
        shadow_rect
    )

    screen.blit(
        title,
        rect
    )

    draw_text(
        "DARK ARCANE ARENA",
        font_tiny,
        (185, 145, 235),
        WIDTH // 2,
        70,
        True
    )


# ============================================================
# SCORE + COMBO
# ============================================================

def draw_score_combo():

    draw_panel(
        pygame.Rect(
            505,
            88,
            270,
            73
        ),
        150,
        (120, 80, 180)
    )

    draw_text(
        f"SCORE  {score}",
        font_medium,
        (255, 225, 120),
        WIDTH // 2,
        108,
        True
    )

    if combo_count >= 2:

        combo_color = (
            255,
            170,
            70
        )

        combo_text = (
            f"{combo_count}x COMBO"
        )

    else:

        combo_color = (
            190,
            180,
            220
        )

        combo_text = (
            f"BEST COMBO x{best_combo}"
        )

    draw_text(
        combo_text,
        font_small,
        combo_color,
        WIDTH // 2,
        138,
        True
    )


# ============================================================
# BATTLE MESSAGE
# ============================================================

def draw_battle_message():

    if time.time() > message_until:
        return

    message_surface = font_medium.render(
        battle_message,
        True,
        (255, 245, 220)
    )

    padding_x = 28
    padding_y = 12

    box = pygame.Surface(
        (
            message_surface.get_width()
            + padding_x * 2,

            message_surface.get_height()
            + padding_y * 2
        ),
        pygame.SRCALPHA
    )

    pygame.draw.rect(
        box,
        (10, 6, 25, 205),
        box.get_rect(),
        border_radius=12
    )

    pygame.draw.rect(
        box,
        (170, 110, 235, 180),
        box.get_rect(),
        2,
        border_radius=12
    )

    box.blit(
        message_surface,
        (
            padding_x,
            padding_y
        )
    )

    rect = box.get_rect(
        center=(
            WIDTH // 2,
            190
        )
    )

    screen.blit(
        box,
        rect
    )


# ============================================================
# SPELL CARD DATA
# ============================================================

SPELL_KEYS = {
    "FIRE": "B",
    "HEAL": "I",
    "ICE": "F",
    "LIGHTNING": "V",
    "SHIELD": "A",
    "WIND": "L"
}


SPELL_CARD_COLORS = {

    "FIRE": (
        255,
        90,
        35
    ),

    "HEAL": (
        70,
        220,
        120
    ),

    "ICE": (
        90,
        205,
        255
    ),

    "LIGHTNING": (
        185,
        100,
        255
    ),

    "SHIELD": (
        90,
        170,
        255
    ),

    "WIND": (
        90,
        230,
        205
    )
}


# ============================================================
# DRAW ONE SPELL CARD
# ============================================================

def draw_spell_card(
    spell,
    x,
    y,
    width=122,
    height=68
):

    color = SPELL_CARD_COLORS[
        spell
    ]

    cooldown = cooldown_remaining(
        spell
    )

    ready = (
        cooldown <= 0
        and
        player_mana >=
        MANA_COST[spell]
    )


    # --------------------------------------------------------
    # Card surface
    # --------------------------------------------------------

    card = pygame.Surface(
        (
            width,
            height
        ),
        pygame.SRCALPHA
    )


    if ready:

        background = (
            12,
            12,
            30,
            220
        )

        border = (
            color[0],
            color[1],
            color[2],
            220
        )

    else:

        background = (
            8,
            8,
            15,
            210
        )

        border = (
            80,
            80,
            95,
            170
        )


    pygame.draw.rect(
        card,
        background,
        card.get_rect(),
        border_radius=10
    )

    pygame.draw.rect(
        card,
        border,
        card.get_rect(),
        2,
        border_radius=10
    )


    # --------------------------------------------------------
    # Active gesture glow
    # --------------------------------------------------------

    if (
        predicted_spell == spell
        and
        prediction_confidence
        >= CONFIDENCE_THRESHOLD
    ):

        pygame.draw.rect(
            card,
            (
                color[0],
                color[1],
                color[2],
                90
            ),
            card.get_rect(),
            border_radius=10
        )

        pygame.draw.rect(
            card,
            (
                255,
                255,
                255,
                230
            ),
            card.get_rect(),
            3,
            border_radius=10
        )


    # --------------------------------------------------------
    # Spell name
    # --------------------------------------------------------

    spell_text = font_small.render(
        spell,
        True,
        (
            245,
            245,
            255
        )
    )

    card.blit(
        spell_text,
        (
            10,
            7
        )
    )


    # --------------------------------------------------------
    # Gesture key
    # --------------------------------------------------------

    key_text = font_tiny.render(
        f"Gesture: {SPELL_KEYS[spell]}",
        True,
        (
            190,
            190,
            215
        )
    )

    card.blit(
        key_text,
        (
            10,
            29
        )
    )


    # --------------------------------------------------------
    # Mana
    # --------------------------------------------------------

    mana_text = font_tiny.render(
        f"{MANA_COST[spell]} MP",
        True,
        (
            100,
            180,
            255
        )
    )

    card.blit(
        mana_text,
        (
            10,
            48
        )
    )


    # --------------------------------------------------------
    # Cooldown
    # --------------------------------------------------------

    if cooldown > 0:

        cooldown_text = font_tiny.render(
            f"{cooldown:.1f}s",
            True,
            (
                255,
                130,
                100
            )
        )

        cooldown_rect = (
            cooldown_text.get_rect()
        )

        cooldown_rect.topright = (
            width - 8,
            48
        )

        card.blit(
            cooldown_text,
            cooldown_rect
        )


    elif (
        player_mana <
        MANA_COST[spell]
    ):

        mana_warning = font_tiny.render(
            "LOW MP",
            True,
            (
                255,
                100,
                100
            )
        )

        mana_warning_rect = (
            mana_warning.get_rect()
        )

        mana_warning_rect.topright = (
            width - 8,
            48
        )

        card.blit(
            mana_warning,
            mana_warning_rect
        )


    else:

        ready_text = font_tiny.render(
            "READY",
            True,
            (
                100,
                255,
                140
            )
        )

        ready_rect = (
            ready_text.get_rect()
        )

        ready_rect.topright = (
            width - 8,
            48
        )

        card.blit(
            ready_text,
            ready_rect
        )


    screen.blit(
        card,
        (
            x,
            y
        )
    )


# ============================================================
# ALL SPELL CARDS
# ============================================================

def draw_spell_cards():

    spells = [
        "FIRE",
        "HEAL",
        "ICE",
        "LIGHTNING",
        "SHIELD",
        "WIND"
    ]

    card_width = 122
    gap = 8

    total_width = (
        len(spells) *
        card_width
        +
        (
            len(spells) - 1
        ) * gap
    )

    start_x = (
        WIDTH // 2 -
        total_width // 2
    )

    y = 637

    for index, spell in enumerate(
        spells
    ):

        x = (
            start_x +
            index *
            (
                card_width +
                gap
            )
        )

        draw_spell_card(
            spell,
            x,
            y,
            card_width,
            68
        )


# ============================================================
# WEBCAM SURFACE
# ============================================================

latest_camera_surface = None


def convert_camera_to_surface(
    frame
):

    # Display should be mirrored.
    display_frame = cv2.flip(
        frame,
        1
    )

    display_frame = cv2.cvtColor(
        display_frame,
        cv2.COLOR_BGR2RGB
    )

    display_frame = np.rot90(
        display_frame
    )

    surface = pygame.surfarray.make_surface(
        display_frame
    )

    return surface


# ============================================================
# DRAW WEBCAM PANEL
# ============================================================

def draw_webcam_panel():

    panel_x = 25
    panel_y = 455

    panel_width = 255
    panel_height = 168


    # --------------------------------------------------------
    # Outer panel
    # --------------------------------------------------------

    draw_panel(
        pygame.Rect(
            panel_x,
            panel_y,
            panel_width,
            panel_height
        ),
        190,
        (70, 140, 230)
    )


    # --------------------------------------------------------
    # Camera image
    # --------------------------------------------------------

    camera_x = (
        panel_x + 9
    )

    camera_y = (
        panel_y + 9
    )

    camera_width = 237
    camera_height = 110


    if latest_camera_surface is not None:

        webcam = (
            pygame.transform.smoothscale(
                latest_camera_surface,
                (
                    camera_width,
                    camera_height
                )
            )
        )

        screen.blit(
            webcam,
            (
                camera_x,
                camera_y
            )
        )

    else:

        pygame.draw.rect(
            screen,
            (
                10,
                10,
                20
            ),
            (
                camera_x,
                camera_y,
                camera_width,
                camera_height
            )
        )

        draw_text(
            "CAMERA",
            font_small,
            (
                160,
                160,
                180
            ),
            camera_x +
            camera_width // 2,
            camera_y +
            camera_height // 2,
            True
        )


    # --------------------------------------------------------
    # Camera border
    # --------------------------------------------------------

    pygame.draw.rect(
        screen,
        (
            110,
            180,
            255
        ),
        (
            camera_x,
            camera_y,
            camera_width,
            camera_height
        ),
        2
    )


    # --------------------------------------------------------
    # Detected spell
    # --------------------------------------------------------

    if (
        predicted_spell != "NONE"
        and
        prediction_confidence
        >= CONFIDENCE_THRESHOLD
    ):

        spell_color = (
            SPELL_CARD_COLORS.get(
                predicted_spell,
                (
                    255,
                    255,
                    255
                )
            )
        )

    else:

        spell_color = (
            180,
            180,
            190
        )


    draw_text(
        f"DETECTED: {predicted_spell}",
        font_small,
        spell_color,
        panel_x + 10,
        panel_y + 125
    )


    # IMPORTANT:
    # This is model confidence,
    # NOT model accuracy.
    draw_text(
        f"Confidence: "
        f"{prediction_confidence * 100:.1f}%",
        font_tiny,
        (
            220,
            220,
            235
        ),
        panel_x + 10,
        panel_y + 146
    )


# ============================================================
# CONTROLS PANEL
# ============================================================

def draw_controls():

    panel = pygame.Rect(
        1000,
        525,
        250,
        98
    )

    draw_panel(
        panel,
        175,
        (
            150,
            80,
            210
        )
    )

    draw_text(
        "CONTROLS",
        font_small,
        (
            230,
            190,
            255
        ),
        1015,
        536
    )

    draw_text(
        "Show gesture to cast",
        font_tiny,
        (
            220,
            220,
            230
        ),
        1015,
        560
    )

    draw_text(
        "R  Restart",
        font_tiny,
        (
            200,
            200,
            220
        ),
        1015,
        580
    )

    draw_text(
        "Q / ESC  Quit",
        font_tiny,
        (
            200,
            200,
            220
        ),
        1015,
        599
    )


# ============================================================
# STATUS INDICATORS
# ============================================================

def draw_status_indicators():

    x = 300
    y = 570

    if player_shield:

        draw_text(
            "SHIELD ACTIVE",
            font_small,
            (
                120,
                220,
                255
            ),
            x,
            y
        )

        y += 22


    if counter_boost:

        draw_text(
            "COUNTER READY +25%",
            font_small,
            (
                255,
                220,
                90
            ),
            x,
            y
        )

        y += 22


    if player_weakened:

        draw_text(
            "ICE WEAKENED",
            font_small,
            (
                120,
                220,
                255
            ),
            x,
            y
        )


# ============================================================
# COMPLETE HUD
# ============================================================

def draw_hud():

    draw_top_hud()

    draw_game_title()

    draw_score_combo()

    draw_enemy_phase()

    draw_battle_message()

    draw_webcam_panel()

    draw_controls()

    draw_status_indicators()

    draw_spell_cards()
# ============================================================
# WEBCAM + DEEP LEARNING PREDICTION
# ============================================================

def process_camera_frame():

    global latest_camera_surface

    global predicted_spell
    global prediction_confidence

    global frame_counter
    global last_timestamp_ms

    global gesture_latched
    global latched_spell
    global release_count


    # ========================================================
    # READ CAMERA
    # ========================================================

    success, raw_frame = camera.read()

    if not success:

        predicted_spell = "NONE"
        prediction_confidence = 0.0

        return


    # ========================================================
    # IMPORTANT
    # Keep RAW frame for MediaPipe / model inference.
    # Only the displayed webcam image is mirrored.
    # ========================================================

    latest_camera_surface = (
        convert_camera_to_surface(
            raw_frame
        )
    )


    frame_counter += 1


    # ========================================================
    # RUN INFERENCE EVERY SECOND FRAME
    # Helps performance.
    # ========================================================

    if frame_counter % 2 != 0:
        return


    # ========================================================
    # BGR -> RGB
    # ========================================================

    rgb_frame = cv2.cvtColor(
        raw_frame,
        cv2.COLOR_BGR2RGB
    )


    # ========================================================
    # MEDIAPIPE IMAGE
    # ========================================================

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # ========================================================
    # MONOTONIC VIDEO TIMESTAMP
    # ========================================================

    timestamp_ms = int(
        time.perf_counter() * 1000
    )

    if timestamp_ms <= last_timestamp_ms:

        timestamp_ms = (
            last_timestamp_ms + 1
        )

    last_timestamp_ms = timestamp_ms


    # ========================================================
    # HAND LANDMARK DETECTION
    # ========================================================

    try:

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

    except Exception as error:

        print(
            "MediaPipe error:",
            error
        )

        return


    # ========================================================
    # NO HAND DETECTED
    # ========================================================

    if not result.hand_landmarks:

        predicted_spell = "NONE"
        prediction_confidence = 0.0

        prediction_history.clear()

        release_count += 1


        # ----------------------------------------------------
        # Release gesture latch
        # ----------------------------------------------------

        if (
            release_count >=
            RELEASE_FRAMES_REQUIRED
        ):

            gesture_latched = False
            latched_spell = None

        return


    # Hand is visible
    release_count = 0


    # ========================================================
    # EXTRACT 21 LANDMARKS
    # ========================================================

    hand = result.hand_landmarks[0]

    landmark_values = []

    for landmark in hand:

        landmark_values.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])


    sample = np.array(
        landmark_values,
        dtype=np.float32
    )


    # ========================================================
    # NORMALIZE EXACTLY LIKE TRAINING
    # ========================================================

    features = normalize_landmarks(
        sample
    )


    features = np.expand_dims(
        features,
        axis=0
    )


    # ========================================================
    # MLP PREDICTION
    # ========================================================

    try:

        prediction = model.predict(
            features,
            verbose=0
        )[0]

    except Exception as error:

        print(
            "Prediction error:",
            error
        )

        return


    class_index = int(
        np.argmax(
            prediction
        )
    )

    confidence = float(
        prediction[
            class_index
        ]
    )

    spell = CLASS_NAMES[
        class_index
    ]


    predicted_spell = spell

    prediction_confidence = confidence


    # ========================================================
    # CONFIDENCE FILTER
    # ========================================================

    if (
        confidence <
        CONFIDENCE_THRESHOLD
    ):

        prediction_history.clear()

        release_count += 1


        if (
            release_count >=
            RELEASE_FRAMES_REQUIRED
        ):

            gesture_latched = False
            latched_spell = None

        return


    # ========================================================
    # ADD TO TEMPORAL HISTORY
    # ========================================================

    prediction_history.append(
        spell
    )


    if (
        len(prediction_history) <
        STABLE_FRAMES
    ):

        return


    # ========================================================
    # CHECK STABILITY
    # ========================================================

    stable_spell = (
        prediction_history[0]
    )

    for item in prediction_history:

        if item != stable_spell:
            return


    # ========================================================
    # GESTURE LATCH
    #
    # Same held gesture cannot repeatedly cast.
    # User must release/change gesture first.
    # ========================================================

    if gesture_latched:

        # ----------------------------------------------------
        # Different valid gesture releases old latch
        # ----------------------------------------------------

        if stable_spell != latched_spell:

            gesture_latched = False
            latched_spell = None

        else:

            return


    # ========================================================
    # CAST STABLE SPELL
    # ========================================================

    cast_successful = cast_player_spell(
        stable_spell
    )


    if cast_successful:

        gesture_latched = True

        latched_spell = (
            stable_spell
        )

        prediction_history.clear()


# ============================================================
# KEYBOARD DEBUG SPELLS
# ============================================================

def handle_debug_spell(
    key
):

    debug_mapping = {

        pygame.K_b:
            "FIRE",

        pygame.K_i:
            "HEAL",

        pygame.K_f:
            "ICE",

        pygame.K_v:
            "LIGHTNING",

        pygame.K_a:
            "SHIELD",

        pygame.K_l:
            "WIND"
    }


    if key in debug_mapping:

        spell = debug_mapping[
            key
        ]

        cast_player_spell(
            spell
        )


# ============================================================
# RESET GAME
# ============================================================

def reset_game():

    global player_hp
    global enemy_hp

    global display_player_hp
    global display_enemy_hp

    global player_mana
    global display_player_mana

    global score

    global player_shield
    global enemy_shield

    global player_shield_until
    global enemy_shield_until

    global player_weakened

    global game_over
    global winner

    global combo_count
    global combo_multiplier
    global best_combo

    global last_attack_spell
    global last_successful_attack_time

    global counter_boost

    global player_last_spell_time

    global enemy_warning
    global enemy_warning_spell
    global enemy_cast_time

    global enemy_next_action
    global enemy_last_spell

    global enemy_combo_spell
    global enemy_combo_time

    global enemy_ultimate
    global enemy_busy_until

    global enemy_rage
    global enemy_final_phase

    global gesture_latched
    global latched_spell
    global release_count

    global predicted_spell
    global prediction_confidence

    global player_cast_until
    global enemy_cast_until

    global player_hit_until
    global enemy_hit_until

    global player_heal_until
    global enemy_heal_until


    # ========================================================
    # HEALTH
    # ========================================================

    player_hp = 100
    enemy_hp = 100

    display_player_hp = 100
    display_enemy_hp = 100


    # ========================================================
    # MANA
    # ========================================================

    player_mana = 100
    display_player_mana = 100


    # ========================================================
    # SCORE
    # ========================================================

    score = 0


    # ========================================================
    # SHIELDS
    # ========================================================

    player_shield = False
    enemy_shield = False

    player_shield_until = 0
    enemy_shield_until = 0


    # ========================================================
    # STATUS
    # ========================================================

    player_weakened = False

    counter_boost = False


    # ========================================================
    # GAME OVER
    # ========================================================

    game_over = False
    winner = None


    # ========================================================
    # COMBO
    # ========================================================

    combo_count = 0
    combo_multiplier = 1.0

    best_combo = 0

    last_attack_spell = None
    last_successful_attack_time = 0


    # ========================================================
    # AI MEMORY
    # ========================================================

    player_attack_memory.clear()


    # ========================================================
    # COOLDOWNS
    # ========================================================

    player_last_spell_time = {

        spell: -999

        for spell in CLASS_NAMES
    }


    # ========================================================
    # PROJECTILES + EFFECTS
    # ========================================================

    projectiles.clear()

    particles.clear()

    floating_texts.clear()

    impact_rings.clear()


    # ========================================================
    # AI
    # ========================================================

    enemy_warning = False
    enemy_warning_spell = None

    enemy_cast_time = 0

    enemy_next_action = (
        time.time() + 3
    )

    enemy_last_spell = None

    enemy_combo_spell = None
    enemy_combo_time = 0

    enemy_ultimate = False

    enemy_busy_until = 0

    enemy_rage = False
    enemy_final_phase = False


    # ========================================================
    # GESTURE
    # ========================================================

    gesture_latched = False
    latched_spell = None

    release_count = 0

    prediction_history.clear()

    predicted_spell = "NONE"

    prediction_confidence = 0.0


    # ========================================================
    # ANIMATION
    # ========================================================

    player_cast_until = 0
    enemy_cast_until = 0

    player_hit_until = 0
    enemy_hit_until = 0

    player_heal_until = 0
    enemy_heal_until = 0


    set_message(
        "BATTLE START!",
        1.5
    )


# ============================================================
# SMOOTH HP + MANA ANIMATION
# ============================================================

def update_display_bars(
    dt
):

    global display_player_hp
    global display_enemy_hp

    global display_player_mana


    speed = (
        85 * dt
    )


    # --------------------------------------------------------
    # Player HP
    # --------------------------------------------------------

    if (
        display_player_hp <
        player_hp
    ):

        display_player_hp = min(
            player_hp,
            display_player_hp +
            speed
        )

    elif (
        display_player_hp >
        player_hp
    ):

        display_player_hp = max(
            player_hp,
            display_player_hp -
            speed
        )


    # --------------------------------------------------------
    # Enemy HP
    # --------------------------------------------------------

    if (
        display_enemy_hp <
        enemy_hp
    ):

        display_enemy_hp = min(
            enemy_hp,
            display_enemy_hp +
            speed
        )

    elif (
        display_enemy_hp >
        enemy_hp
    ):

        display_enemy_hp = max(
            enemy_hp,
            display_enemy_hp -
            speed
        )


    # --------------------------------------------------------
    # Mana
    # --------------------------------------------------------

    mana_speed = (
        110 * dt
    )

    if (
        display_player_mana <
        player_mana
    ):

        display_player_mana = min(
            player_mana,
            display_player_mana +
            mana_speed
        )

    elif (
        display_player_mana >
        player_mana
    ):

        display_player_mana = max(
            player_mana,
            display_player_mana -
            mana_speed
        )


# ============================================================
# PLAYER MANA REGENERATION
# ============================================================

def update_mana(
    dt
):

    global player_mana


    if game_over:
        return


    player_mana += (
        MANA_REGEN_PER_SECOND *
        dt
    )

    player_mana = min(
        MAX_MANA,
        player_mana
    )


# ============================================================
# SHIELD TIMER UPDATE
# ============================================================

def update_shields():

    global player_shield
    global enemy_shield


    now = time.time()


    if (
        player_shield
        and
        now >
        player_shield_until
    ):

        player_shield = False


    if (
        enemy_shield
        and
        now >
        enemy_shield_until
    ):

        enemy_shield = False


# ============================================================
# COMBO TIMEOUT
# ============================================================

def update_combo_timeout():

    global combo_count
    global combo_multiplier
    global last_attack_spell


    if combo_count <= 0:
        return


    if (
        time.time() -
        last_successful_attack_time
        > 5.0
    ):

        combo_count = 0
        combo_multiplier = 1.0

        last_attack_spell = None


# ============================================================
# GAME OVER CHECK
# ============================================================

def check_game_over():

    global game_over
    global winner
    global score


    if game_over:
        return


    # ========================================================
    # PLAYER WINS
    # ========================================================

    if enemy_hp <= 0:

        game_over = True
        winner = "PLAYER"

        score += 50


        # Large final explosion
        create_explosion(
            ENEMY_X,
            ENEMY_Y,
            (
                210,
                70,
                255
            ),
            110,
            100,
            500
        )

        create_lightning_sparks(
            ENEMY_X,
            ENEMY_Y,
            65
        )

        create_impact_ring(
            ENEMY_X,
            ENEMY_Y,
            (
                255,
                100,
                180
            ),
            210
        )

        start_screen_flash(
            (
                255,
                210,
                255
            ),
            200
        )

        start_screen_shake(
            16,
            0.6
        )

        set_message(
            "DARK SORCERER DEFEATED!",
            3.0
        )


    # ========================================================
    # PLAYER LOSES
    # ========================================================

    elif player_hp <= 0:

        game_over = True
        winner = "ENEMY"


        create_explosion(
            PLAYER_X,
            PLAYER_Y,
            (
                80,
                140,
                255
            ),
            90,
            80,
            400
        )

        create_impact_ring(
            PLAYER_X,
            PLAYER_Y,
            (
                100,
                180,
                255
            ),
            180
        )

        start_screen_flash(
            (
                130,
                80,
                180
            ),
            150
        )

        start_screen_shake(
            12,
            0.5
        )

        set_message(
            "THE DARK SORCERER PREVAILS...",
            3.0
        )


# ============================================================
# GAME OVER SCREEN
# ============================================================

def draw_game_over():

    if not game_over:
        return


    # ========================================================
    # DARK CINEMATIC OVERLAY
    # ========================================================

    overlay = pygame.Surface(
        (
            WIDTH,
            HEIGHT
        ),
        pygame.SRCALPHA
    )

    overlay.fill(
        (
            5,
            3,
            15,
            185
        )
    )

    screen.blit(
        overlay,
        (
            0,
            0
        )
    )


    # ========================================================
    # RESULT
    # ========================================================

    if winner == "PLAYER":

        title = (
            "VICTORY"
        )

        subtitle = (
            "THE DARK SORCERER HAS FALLEN"
        )

        title_color = (
            255,
            220,
            110
        )

    else:

        title = (
            "DEFEAT"
        )

        subtitle = (
            "THE ARCANE MAGE HAS FALLEN"
        )

        title_color = (
            255,
            90,
            110
        )


    # ========================================================
    # TITLE GLOW
    # ========================================================

    glow_circle(
        screen,
        (
            WIDTH // 2,
            260
        ),
        70,
        title_color
    )


    # ========================================================
    # TITLE
    # ========================================================

    title_surface = font_huge.render(
        title,
        True,
        title_color
    )

    title_shadow = font_huge.render(
        title,
        True,
        (
            10,
            5,
            20
        )
    )

    title_rect = (
        title_surface.get_rect(
            center=(
                WIDTH // 2,
                250
            )
        )
    )

    shadow_rect = (
        title_shadow.get_rect(
            center=(
                WIDTH // 2 + 5,
                255
            )
        )
    )

    screen.blit(
        title_shadow,
        shadow_rect
    )

    screen.blit(
        title_surface,
        title_rect
    )


    # ========================================================
    # SUBTITLE
    # ========================================================

    draw_text(
        subtitle,
        font_medium,
        (
            225,
            215,
            240
        ),
        WIDTH // 2,
        325,
        True
    )


    # ========================================================
    # RESULTS PANEL
    # ========================================================

    result_rect = pygame.Rect(
        WIDTH // 2 - 200,
        365,
        400,
        150
    )

    draw_panel(
        result_rect,
        220,
        (
            150,
            100,
            220
        )
    )


    draw_text(
        f"FINAL SCORE: {score}",
        font_large,
        (
            255,
            225,
            110
        ),
        WIDTH // 2,
        400,
        True
    )


    # FIXED:
    # Shows the highest combo achieved,
    # not the combo remaining at game end.
    draw_text(
        f"BEST COMBAT COMBO: x{best_combo}",
        font_medium,
        (
            210,
            180,
            255
        ),
        WIDTH // 2,
        445,
        True
    )


    draw_text(
        "R — PLAY AGAIN",
        font_small,
        (
            150,
            220,
            255
        ),
        WIDTH // 2,
        485,
        True
    )


    draw_text(
        "Q / ESC — QUIT",
        font_small,
        (
            190,
            190,
            205
        ),
        WIDTH // 2,
        540,
        True
    )
    # ============================================================
# UPDATE PROJECTILES
# ============================================================

def update_projectiles(dt):

    for projectile in projectiles[:]:

        projectile.update(dt)

        if not projectile.active:

            if projectile in projectiles:
                projectiles.remove(
                    projectile
                )


# ============================================================
# DRAW PROJECTILES
# ============================================================

def draw_projectiles():

    for projectile in projectiles:

        projectile.draw(
            screen
        )


# ============================================================
# DRAW RAGE / FINAL PHASE SCREEN EFFECT
# ============================================================

def draw_phase_overlay():

    now = time.time()


    # --------------------------------------------------------
    # FINAL PHASE
    # --------------------------------------------------------

    if enemy_final_phase:

        pulse = (
            18 +
            int(
                abs(
                    math.sin(
                        now * 5
                    )
                ) * 15
            )
        )

        overlay = pygame.Surface(
            (
                WIDTH,
                HEIGHT
            ),
            pygame.SRCALPHA
        )

        # Dark red/purple edge feeling
        pygame.draw.rect(
            overlay,
            (
                100,
                0,
                35,
                pulse
            ),
            (
                0,
                0,
                WIDTH,
                HEIGHT
            ),
            18
        )

        pygame.draw.rect(
            overlay,
            (
                150,
                30,
                120,
                pulse
            ),
            (
                18,
                18,
                WIDTH - 36,
                HEIGHT - 36
            ),
            5
        )

        screen.blit(
            overlay,
            (
                0,
                0
            )
        )


    # --------------------------------------------------------
    # RAGE
    # --------------------------------------------------------

    elif enemy_rage:

        pulse = (
            8 +
            int(
                abs(
                    math.sin(
                        now * 4
                    )
                ) * 8
            )
        )

        overlay = pygame.Surface(
            (
                WIDTH,
                HEIGHT
            ),
            pygame.SRCALPHA
        )

        pygame.draw.rect(
            overlay,
            (
                100,
                20,
                90,
                pulse
            ),
            (
                0,
                0,
                WIDTH,
                HEIGHT
            ),
            10
        )

        screen.blit(
            overlay,
            (
                0,
                0
            )
        )


# ============================================================
# DRAW BATTLEFIELD
# ============================================================

def draw_battlefield():

    # --------------------------------------------------------
    # Background first
    # --------------------------------------------------------

    draw_background()


    # --------------------------------------------------------
    # Character artwork
    # --------------------------------------------------------

    draw_player()

    draw_enemy()


    # --------------------------------------------------------
    # Heal effects behind shields/projectiles
    # --------------------------------------------------------

    draw_heal_visuals()


    # --------------------------------------------------------
    # Shields
    # --------------------------------------------------------

    draw_shields()


    # --------------------------------------------------------
    # Enemy attack warning
    # --------------------------------------------------------

    draw_enemy_warning()


    # --------------------------------------------------------
    # Moving spell attacks
    # --------------------------------------------------------

    draw_projectiles()


    # --------------------------------------------------------
    # Particles / impact rings / damage numbers
    # --------------------------------------------------------

    draw_visual_effects()


    # --------------------------------------------------------
    # Rage / Final Phase screen effect
    # --------------------------------------------------------

    draw_phase_overlay()


    # --------------------------------------------------------
    # HUD must stay above battle effects
    # --------------------------------------------------------

    draw_hud()


    # --------------------------------------------------------
    # Screen flash
    # --------------------------------------------------------

    draw_screen_flash()


    # --------------------------------------------------------
    # Game over overlay LAST
    # --------------------------------------------------------

    draw_game_over()


# ============================================================
# START BATTLE
# ============================================================

reset_game()


# ============================================================
# MAIN GAME LOOP
# ============================================================

running = True

previous_time = time.perf_counter()


while running:

    # ========================================================
    # DELTA TIME
    # ========================================================

    current_time = time.perf_counter()

    dt = (
        current_time -
        previous_time
    )

    previous_time = current_time


    # Prevent huge animation jumps
    dt = min(
        dt,
        0.05
    )


    # ========================================================
    # EVENTS
    # ========================================================

    for event in pygame.event.get():

        # ----------------------------------------------------
        # Window closed
        # ----------------------------------------------------

        if event.type == pygame.QUIT:

            running = False


        # ----------------------------------------------------
        # Keyboard
        # ----------------------------------------------------

        elif event.type == pygame.KEYDOWN:

            # Quit
            if (
                event.key == pygame.K_q
                or
                event.key == pygame.K_ESCAPE
            ):

                running = False


            # Restart
            elif event.key == pygame.K_r:

                reset_game()


            # Debug spell controls
            # B = Fire
            # I = Heal
            # F = Ice
            # V = Lightning
            # A = Shield
            # L = Wind
            elif not game_over:

                handle_debug_spell(
                    event.key
                )


    # ========================================================
    # CAMERA + DEEP LEARNING
    # ========================================================

    if not game_over:

        process_camera_frame()


    # ========================================================
    # BATTLE UPDATES
    # ========================================================

    if not game_over:

        # ----------------------------------------------------
        # Mana regeneration
        # ----------------------------------------------------

        update_mana(
            dt
        )


        # ----------------------------------------------------
        # Shield expiration
        # ----------------------------------------------------

        update_shields()


        # ----------------------------------------------------
        # Combo expiration
        # ----------------------------------------------------

        update_combo_timeout()


        # ----------------------------------------------------
        # AI opponent
        # ----------------------------------------------------

        update_ai()


        # ----------------------------------------------------
        # Moving attacks
        # ----------------------------------------------------

        update_projectiles(
            dt
        )


        # ----------------------------------------------------
        # Check victory / defeat
        # ----------------------------------------------------

        check_game_over()


    # ========================================================
    # VISUAL UPDATES
    # Keep effects moving even after game ends.
    # ========================================================

    update_visual_effects(
        dt
    )


    # ========================================================
    # SMOOTH HP / MANA BARS
    # ========================================================

    update_display_bars(
        dt
    )


    # ========================================================
    # SCREEN SHAKE
    # ========================================================

    shake_x, shake_y = (
        get_screen_shake()
    )


    # ========================================================
    # DRAW EVERYTHING TO TEMPORARY BATTLE SURFACE
    #
    # We first draw normally.
    # If screen shake is active, move the complete image.
    # ========================================================

    if (
        shake_x != 0
        or
        shake_y != 0
    ):

        # Save current screen
        battle_snapshot = pygame.Surface(
            (
                WIDTH,
                HEIGHT
            )
        )

        # Draw complete frame
        draw_battlefield()

        battle_snapshot.blit(
            screen,
            (
                0,
                0
            )
        )


        # Clear behind moving screen
        screen.fill(
            (
                5,
                3,
                15
            )
        )


        # Shake complete scene
        screen.blit(
            battle_snapshot,
            (
                shake_x,
                shake_y
            )
        )

    else:

        draw_battlefield()


    # ========================================================
    # UPDATE DISPLAY
    # ========================================================

    pygame.display.flip()


    # ========================================================
    # 60 FPS
    # ========================================================

    clock.tick(
        FPS
    )


# ============================================================
# CLEAN SHUTDOWN
# ============================================================

print(
    "Closing SpellVision..."
)


# ------------------------------------------------------------
# Release webcam
# ------------------------------------------------------------

try:

    if camera is not None:

        camera.release()

except Exception:

    pass


# ------------------------------------------------------------
# Close MediaPipe
# ------------------------------------------------------------

try:

    landmarker.close()

except Exception:

    pass


# ------------------------------------------------------------
# Close OpenCV windows if any exist
# ------------------------------------------------------------

try:

    cv2.destroyAllWindows()

except Exception:

    pass


# ------------------------------------------------------------
# Close Pygame
# ------------------------------------------------------------

pygame.quit()

sys.exit()