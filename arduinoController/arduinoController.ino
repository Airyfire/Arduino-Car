/**
 * Robot Car Motor Controller with Dead-Man's Switch
 * Target: Arduino UNO (Optimized to save SRAM)
 * Architecture: L298N Dual H-Bridge
 */

// ==========================================
// PIN CONFIGURATION
// ==========================================
const int enA = 5;  // PWM speed control pin (Left)
const int in1 = 7;  // Direction pin 1
const int in2 = 6;  // Direction pin 2

const int in3 = 8;  // Direction pin 3
const int in4 = 9;  // Direction pin 4
const int enB = 10; // PWM speed control pin (Right)
const int linkLed = 13; // Link status LED

// ==========================================
// SAFETY & BUFFER SETTINGS
// ==========================================
unsigned long lastHeartbeatTime = 0;
// Must exceed the Pi's serial turnaround window to avoid false emergency cuts.
const unsigned long HEARTBEAT_TIMEOUT = 1200; 

// Buffer to store incoming serial data
const byte MAX_CHARS = 32;
char receivedChars[MAX_CHARS];
byte ndx = 0;
bool newData = false;

void setup() {
  Serial.begin(115200);
  
  pinMode(enA, OUTPUT);
  pinMode(enB, OUTPUT);
  pinMode(in1, OUTPUT);
  pinMode(in2, OUTPUT);
  pinMode(in3, OUTPUT);
  pinMode(in4, OUTPUT);
  pinMode(linkLed, OUTPUT);
  
  stopMotors(); 
  digitalWrite(linkLed, LOW);
  
  // Explicitly clear any initial serial buffer garbage on boot
  while (Serial.available() > 0) {
    Serial.read();
  }
  
  lastHeartbeatTime = millis();
  Serial.println("READY");
}
void loop() {
  // 1. DEAD-MAN'S SWITCH CHECK
  if (millis() - lastHeartbeatTime > HEARTBEAT_TIMEOUT) {
    stopMotors();
    digitalWrite(linkLed, LOW);
    ndx = 0; // Clear any residual buffer chars
  }

  // 2. NON-BLOCKING SERIAL RECEIVE
  recvWithEndMarker();

  // 3. PARSE PACKET ONCE RECEIVED
  if (newData == true) {
    parseAndExecute();
    newData = false;
  }
}

void recvWithEndMarker() {
  while (Serial.available() > 0 && newData == false) {
    char rc = Serial.read();

    if (rc != '\n' && rc != '\r') {
      receivedChars[ndx] = rc;
      ndx++;
      if (ndx >= MAX_CHARS) {
        ndx = MAX_CHARS - 1; // Prevent overflow
      }
    } else {
      receivedChars[ndx] = '\0'; // Terminate the C-style string
      ndx = 0;
      newData = true;
    }
  }
}

void parseAndExecute() {
  char *strtokIndx; 

  // Token 1: Command Label
  strtokIndx = strtok(receivedChars, ",");
  if (strtokIndx == NULL) return;
  char cmd[12];
  strncpy(cmd, strtokIndx, sizeof(cmd) - 1);
  cmd[sizeof(cmd) - 1] = '\0';

  // Token 2: Left Motor Speed
  strtokIndx = strtok(NULL, ",");
  if (strtokIndx == NULL) return;
  int leftSpeed = atoi(strtokIndx);

  // Token 3: Right Motor Speed
  strtokIndx = strtok(NULL, ",");
  if (strtokIndx == NULL) return;
  int rightSpeed = atoi(strtokIndx);

  // Token 4: Duration (Placeholder)
  strtokIndx = strtok(NULL, ",");
  if (strtokIndx == NULL) return;
  long duration = atol(strtokIndx);

  // Reset safety heartbeat timer
  lastHeartbeatTime = millis();
  digitalWrite(linkLed, HIGH);

  if (strcmp(cmd, "HB") == 0) {
    Serial.println("ACK,STATUS_OK");
  } else {
    executeDrive(cmd, leftSpeed, rightSpeed);
    Serial.println("ACK,EXECUTING_CMD");
  }
}

void executeDrive(const char* cmd, int leftSpeed, int rightSpeed) {
  if (strcmp(cmd, "STOP") == 0) {
    stopMotors();
    return;
  }
  
  setMotorDirections(leftSpeed, rightSpeed);
  
  analogWrite(enA, abs(leftSpeed));
  analogWrite(enB, abs(rightSpeed));
}

void setMotorDirections(int leftSpeed, int rightSpeed) {
  if (leftSpeed >= 0) {
    digitalWrite(in1, HIGH);
    digitalWrite(in2, LOW);
  } else {
    digitalWrite(in1, LOW);
    digitalWrite(in2, HIGH);
  }
  
  if (rightSpeed >= 0) {
    digitalWrite(in3, HIGH);
    digitalWrite(in4, LOW);
  } else {
    digitalWrite(in3, LOW);
    digitalWrite(in4, HIGH);
  }
}

void stopMotors() {
  digitalWrite(in1, LOW);
  digitalWrite(in2, LOW);
  digitalWrite(in3, LOW);
  digitalWrite(in4, LOW);
  analogWrite(enA, 0);
  analogWrite(enB, 0);
}
