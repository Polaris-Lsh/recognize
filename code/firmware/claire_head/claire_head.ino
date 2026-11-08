// Claire minimal two-axis head firmware.
// Board: ESP32-S3. Pan GPIO4, Tilt GPIO5. External 5V servo supply, common GND.
// Protocol: P,<pan>,<tilt>\n -> S,<ms>,<pan>,<tilt>,<target_pan>,<target_tilt>\n
// No camera, WiFi, OLED or IMU in the critical path.

#include <ESP32Servo.h>

constexpr int PAN_PIN = 4;
constexpr int TILT_PIN = 5;
constexpr float PAN_LIMIT = 60.0f;
constexpr float TILT_LIMIT = 30.0f;
constexpr float MAX_SPEED_DEG_S = 75.0f;
constexpr unsigned long STATUS_PERIOD_MS = 50;

Servo panServo;
Servo tiltServo;
float pan = 0.0f;
float tilt = 0.0f;
float targetPan = 0.0f;
float targetTilt = 0.0f;
unsigned long previousUpdate = 0;
unsigned long previousStatus = 0;
String inputLine;

float clampf(float value, float low, float high) {
  return max(low, min(high, value));
}

float moveToward(float current, float target, float maxDelta) {
  const float delta = clampf(target - current, -maxDelta, maxDelta);
  return current + delta;
}

void writeServos() {
  panServo.write(static_cast<int>(round(90.0f + pan)));
  tiltServo.write(static_cast<int>(round(90.0f + tilt)));
}

void sendStatus() {
  Serial.print("S,");
  Serial.print(millis());
  Serial.print(',');
  Serial.print(pan, 2);
  Serial.print(',');
  Serial.print(tilt, 2);
  Serial.print(',');
  Serial.print(targetPan, 2);
  Serial.print(',');
  Serial.println(targetTilt, 2);
}

void handleCommand(const String& line) {
  if (line == "Z") {
    targetPan = 0.0f;
    targetTilt = 0.0f;
    return;
  }
  if (line == "?") {
    sendStatus();
    return;
  }
  if (!line.startsWith("P,")) return;

  const int secondComma = line.indexOf(',', 2);
  if (secondComma < 0) return;
  const float newPan = line.substring(2, secondComma).toFloat();
  const float newTilt = line.substring(secondComma + 1).toFloat();
  targetPan = clampf(newPan, -PAN_LIMIT, PAN_LIMIT);
  targetTilt = clampf(newTilt, -TILT_LIMIT, TILT_LIMIT);
}

void setup() {
  Serial.begin(115200);
  inputLine.reserve(64);
  panServo.setPeriodHertz(50);
  tiltServo.setPeriodHertz(50);
  panServo.attach(PAN_PIN, 500, 2500);
  tiltServo.attach(TILT_PIN, 500, 2500);
  writeServos();
  previousUpdate = millis();
  previousStatus = previousUpdate;
  Serial.println("READY,claire_head,v1");
}

void loop() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n') {
      inputLine.trim();
      if (inputLine.length() > 0) handleCommand(inputLine);
      inputLine = "";
    } else if (c != '\r' && inputLine.length() < 60) {
      inputLine += c;
    }
  }

  const unsigned long now = millis();
  const float dt = (now - previousUpdate) / 1000.0f;
  if (dt >= 0.005f) {
    const float maxDelta = MAX_SPEED_DEG_S * dt;
    pan = moveToward(pan, targetPan, maxDelta);
    tilt = moveToward(tilt, targetTilt, maxDelta);
    writeServos();
    previousUpdate = now;
  }
  if (now - previousStatus >= STATUS_PERIOD_MS) {
    sendStatus();
    previousStatus = now;
  }
}
