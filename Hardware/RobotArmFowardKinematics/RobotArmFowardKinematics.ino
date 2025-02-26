#include <ESP32Servo.h>

#define SERVO_PIN_Link2 26 // ESP32 pin GPIO26 connected to servo motor
#define SERVO_PIN_Link1 33

Servo Link2;
Servo Link1;

void setup() {
  Link2.attach(SERVO_PIN_Link2);  // attaches the servo on ESP32 pin
  Link1.attach(SERVO_PIN_Link1);
}

void loop() {
  for (int i = 0; i <= 180; i++) {
    Link2.write(i);
    Link1.write(i + 90); // Ajusta el desfase sumando 90 grados
    delay(15);
  }
  for (int i = 180; i >= 0; i--) {
    Link2.write(i);
    Link1.write(i + 90); // Ajusta el desfase sumando 90 grados
    delay(15);
  }
}
