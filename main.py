import pygame
import tensorflow as tf
import cv2
from src.utils import load_graph, detect_hands, predict
import numpy as np
# ------------------ CONSTANTS ------------------
GREEN = (0, 255, 0)
RED = (0, 0, 255)
ORANGE = (0, 128, 255)

WIDTH, HEIGHT = 1200, 600
BORDER = 20
FRAMERATE = 30

fgcolor = pygame.Color("white")
bgcolor = pygame.Color("black")

# ------------------ TF FLAGS ------------------
tf.compat.v1.flags.DEFINE_integer("width", 640, "Camera width")
tf.compat.v1.flags.DEFINE_integer("height", 480, "Camera height")
tf.compat.v1.flags.DEFINE_float("threshold", 0.6, "Threshold")
tf.compat.v1.flags.DEFINE_float("alpha", 0.3, "Transparency")
tf.compat.v1.flags.DEFINE_string(
    "pre_trained_model_path",
    "src/pretrained_model.pb",
    "Path"
)
FLAGS = tf.compat.v1.flags.FLAGS

graph, sess = load_graph(FLAGS.pre_trained_model_path)

# ------------------ CAMERA ------------------
cam_id = int(input("Camera id (0/1/2): "))
cap = cv2.VideoCapture(cam_id)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FLAGS.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FLAGS.height)

# ------------------ PYGAME ------------------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Hand Pong")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 28)

# ------------------ CLASSES ------------------
class Ball:
    RADIUS = 20
    VELOCITY = 15

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.vx = 0
        self.vy = 0

    def start(self):
        self.vx = -self.VELOCITY
        self.vy = -self.VELOCITY

    def show(self, c):
        pygame.draw.circle(screen, c, (int(self.x), int(self.y)), self.RADIUS)

    def update(self):
        self.show(bgcolor)

        self.x += self.vx
        self.y += self.vy

        # Top / bottom collision
        if self.y < BORDER + self.RADIUS or self.y > HEIGHT - BORDER - self.RADIUS:
            self.vy *= -1

        # Right paddle
        if (
            self.x + self.RADIUS > WIDTH - Paddle.WIDTH and
            abs(self.y - paddle1.y) < Paddle.HEIGHT // 2
        ):
            self.vx *= -1

        # Left paddle
        if (
            self.x - self.RADIUS < Paddle.WIDTH and
            abs(self.y - paddle2.y) < Paddle.HEIGHT // 2
        ):
            self.vx *= -1

        self.show(fgcolor)

class Paddle:
    WIDTH = 20
    HEIGHT = 100
    STEP = 20

    def __init__(self, y, pid):
        self.y = y
        self.id = pid

    def show(self, c):
        x = WIDTH - self.WIDTH if self.id == 1 else 0
        pygame.draw.rect(
            screen,
            c,
            (x, self.y - self.HEIGHT // 2, self.WIDTH, self.HEIGHT)
        )

    def clamp(self):
        if self.y < BORDER + self.HEIGHT // 2:
            self.y = BORDER + self.HEIGHT // 2
        if self.y > HEIGHT - BORDER - self.HEIGHT // 2:
            self.y = HEIGHT - BORDER - self.HEIGHT // 2

# ------------------ GAME SETUP ------------------
ball = Ball(WIDTH // 2, HEIGHT // 2)
paddle1 = Paddle(HEIGHT // 2, 1)
paddle2 = Paddle(HEIGHT // 2, 2)

game_started = False
running = True

# ------------------ MAIN LOOP ------------------
while running:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    f1 = rgb.copy()
    f2 = rgb.copy()
    f1[:, :2 * int(FLAGS.width / 3)] = 0
    f2[:, int(FLAGS.width / 3):] = 0

    b1, s1, c1 = detect_hands(f1, graph, sess)
    b2, s2, c2 = detect_hands(f2, graph, sess)

    results1 = predict(b1, s1, c1, FLAGS.threshold, FLAGS.width / 3, FLAGS.height)
    results2 = predict(b2, s2, c2, FLAGS.threshold, FLAGS.width / 3, FLAGS.height)

    # -------- Paddle Control --------
    if len(results1) == 1:
        _, _, y_min, y_max, category = results1[0]
        y = int((y_min + y_max) / 2)
        if category == "Open":
            if y < FLAGS.height / 2:
                paddle1.y -= Paddle.STEP
            else:
                paddle1.y += Paddle.STEP

    if len(results2) == 1:
        _, _, y_min, y_max, category = results2[0]
        y = int((y_min + y_max) / 2)
        if category == "Open":
            if y < FLAGS.height / 2:
                paddle2.y -= Paddle.STEP
            else:
                paddle2.y += Paddle.STEP

    paddle1.clamp()
    paddle2.clamp()

    # -------- Overlay UI --------
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (int(FLAGS.width / 3), int(FLAGS.height / 2)), ORANGE, -1)
    cv2.rectangle(overlay, (0, int(FLAGS.height / 2)), (int(FLAGS.width / 3), FLAGS.height), GREEN, -1)
    cv2.rectangle(overlay, (int(2 * FLAGS.width / 3), 0), (FLAGS.width, int(FLAGS.height / 2)), ORANGE, -1)
    cv2.rectangle(overlay, (int(2 * FLAGS.width / 3), int(FLAGS.height / 2)), (FLAGS.width, FLAGS.height), GREEN, -1)
    cv2.addWeighted(overlay, FLAGS.alpha, frame, 1 - FLAGS.alpha, 0, frame)

    cv2.imshow("Hand Feed", frame)

    # -------- Pygame Render --------
    screen.fill(bgcolor)
    pygame.draw.rect(screen, fgcolor, (0, 0, WIDTH, BORDER))
    pygame.draw.rect(screen, fgcolor, (0, HEIGHT - BORDER, WIDTH, BORDER))

    if not game_started:
        text = font.render("Press SPACE to Start", True, fgcolor)
        screen.blit(text, (WIDTH // 2 - 120, HEIGHT // 2 - 50))
    else:
        ball.update()
        
        # Check if someone missed the ball
        if ball.x < 0 or ball.x > WIDTH:
            game_started = False
            ball.x, ball.y = WIDTH // 2, HEIGHT // 2
            ball.vx, ball.vy = 0, 0
            # You could add a 'Score' update here later!

    paddle1.show(fgcolor)
    paddle2.show(fgcolor)

    pygame.display.flip()
    clock.tick(FRAMERATE)

    # -------- Events --------
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                if not game_started:
                    game_started = True
                    ball.start()
            if event.key == pygame.K_ESCAPE:
                running = False

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False

# ------------------ CLEANUP ------------------
cap.release()
cv2.destroyAllWindows()
pygame.quit()
