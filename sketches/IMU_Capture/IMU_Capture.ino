#include <ArduinoBLE.h>
#include <math.h>

// Set to 0 for the original Nano 33 BLE Sense (LSM9DS1).
#define NANO_SENSE_REV2 1
#if NANO_SENSE_REV2
#include <Arduino_BMI270_BMM150.h>
#else
#include <Arduino_LSM9DS1.h>
#endif

const char* deviceName = "GymIMU-A";
BLEService imuService("dc270001-f567-4aaa-ac21-c53391aa7800");
BLEByteCharacteristic control("dc270002-f567-4aaa-ac21-c53391aa7800", BLEWrite);
BLECharacteristic samples("dc270003-f567-4aaa-ac21-c53391aa7800", BLENotify, 16, true);

bool streaming = false;
uint32_t sequence = 0;
uint32_t lastSample = 0;
constexpr uint32_t sampleIntervalMs = 20;  // Target 50 Hz.

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  if (!IMU.begin() || !BLE.begin()) {
    digitalWrite(LED_BUILTIN, HIGH);
    while (true) delay(1000);
  }
  BLE.setLocalName(deviceName);
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(control);
  imuService.addCharacteristic(samples);
  BLE.addService(imuService);
  BLE.advertise();
}

void loop() {
  BLE.poll();
  if (!BLE.connected()) {
    streaming = false;
    return;
  }
  if (control.written()) {
    streaming = control.value() == 'S';
    sequence = 0;
    lastSample = millis();
  }

  const uint32_t now = millis();
  if (!streaming || !samples.subscribed() ||
      now - lastSample < sampleIntervalMs ||
      !IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) {
    return;
  }

  float axes[6];
  if (!IMU.readAcceleration(axes[0], axes[1], axes[2]) ||
      !IMU.readGyroscope(axes[3], axes[4], axes[5])) {
    return;
  }
  lastSample = now;

  // Little-endian uint32 counter, then six int16 axes in milli-g and 0.1 dps.
  uint8_t packet[16];
  for (int i = 0; i < 4; ++i) packet[i] = sequence >> (8 * i);
  ++sequence;
  for (int i = 0; i < 6; ++i) {
    const float scaled = axes[i] * (i < 3 ? 1000.0f : 10.0f);
    const uint16_t value = static_cast<int16_t>(
        lroundf(constrain(scaled, -32768.0f, 32767.0f)));
    packet[4 + 2 * i] = value & 0xff;
    packet[5 + 2 * i] = value >> 8;
  }
  samples.writeValue(packet, sizeof(packet));
}
