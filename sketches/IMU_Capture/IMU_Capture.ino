// Set to 0 for the original Nano 33 BLE Sense (LSM9DS1).
#define NANO_SENSE_REV2 1
#if NANO_SENSE_REV2
#include <Arduino_BMI270_BMM150.h>
#else
#include <Arduino_LSM9DS1.h>
#endif

bool imuReady;
bool streaming = false;

void setup() {
  Serial.begin(115200);
  imuReady = IMU.begin();
}

void loop() {
  if (Serial.available()) {
    switch (Serial.read()) {
      case 'S':
        streaming = imuReady;
        Serial.println(imuReady ? "STARTED" : "ERROR: IMU initialization failed");
        break;
      case 'X':
        streaming = false;
        Serial.println("STOPPED");
        break;
    }
  }

  if (!streaming || !Serial || !IMU.accelerationAvailable() ||
      !IMU.gyroscopeAvailable()) {
    return;
  }

  float ax, ay, az, gx, gy, gz;
  if (!IMU.readAcceleration(ax, ay, az) || !IMU.readGyroscope(gx, gy, gz)) {
    return;
  }
  Serial.print(ax, 6); Serial.print(',');
  Serial.print(ay, 6); Serial.print(',');
  Serial.print(az, 6); Serial.print(',');
  Serial.print(gx, 6); Serial.print(',');
  Serial.print(gy, 6); Serial.print(',');
  Serial.println(gz, 6);
}
