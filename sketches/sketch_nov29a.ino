#include <ArduinoBLE.h>
#include <Arduino_LSM9DS1.h>

// 换成128位的自定义UUID，绝对不会冲突
BLEService imuService("19B10000-E8F2-537E-4F6C-D104768A1214"); 
BLEStringCharacteristic imuDataChar("19B10001-E8F2-537E-4F6C-D104768A1214", BLERead | BLENotify, 100); 

void setup() {
  Serial.begin(9600);
  //while (!Serial);
  
  if (!IMU.begin()) {
    Serial.println("IMU 初始化失败!");
    while (1);
  }

  if (!BLE.begin()) {
    Serial.println("BLE 初始化失败!");
    while (1);
  }

  BLE.setLocalName("Nano33_Sensor"); 
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(imuDataChar);
  BLE.addService(imuService);
  
  BLE.advertise();
  Serial.println("蓝牙已开启，等待电脑连接...");
}

void loop() {
  BLEDevice central = BLE.central();

  if (central) {
    Serial.print("电脑已连接! MAC地址: ");
    Serial.println(central.address());

    while (central.connected()) {
      float aX, aY, aZ, gX, gY, gZ;
      
      if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
        IMU.readAcceleration(aX, aY, aZ);
        IMU.readGyroscope(gX, gY, gZ);

        String dataString = String(aX, 3) + "," + String(aY, 3) + "," + String(aZ, 3) + "," + 
                            String(gX, 3) + "," + String(gY, 3) + "," + String(gZ, 3);
        
        imuDataChar.writeValue(dataString); 
        delay(20); 
      }
    }
    Serial.println("电脑断开了连接。");
  }
}