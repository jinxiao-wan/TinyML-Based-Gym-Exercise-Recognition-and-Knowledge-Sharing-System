#include <Arduino_LSM9DS1.h>
#include <ArduTFLite.h>
#include "model.h"

const float accelerationThreshold = 1.5;
const int numSamples = 119;
int samplesRead = numSamples;

constexpr int tensorArenaSize = 32 * 1024; // 保持 32KB
alignas(16) byte tensorArena[tensorArenaSize];

const char* GESTURES[] = {
  "Biceps Curl",
  "Lateral Raise"
};
#define NUM_GESTURES (sizeof(GESTURES) / sizeof(GESTURES[0]))

void setup() {
  Serial.begin(9600);
  while (!Serial);

  if (!IMU.begin()) {
    Serial.println("IMU 初始化失败!");
    while (1);
  }

  Serial.println("正在初始化模型...");
  if (!modelInit(model, tensorArena, tensorArenaSize)) {
    Serial.println("模型初始化失败!");
    while (1);
  }
  Serial.println("模型初始化成功，等待动作触发...");
}

void loop() {
  float aX, aY, aZ, gX, gY, gZ;

  // 1. 等待运动触发
  if (samplesRead == numSamples) {
    if (IMU.accelerationAvailable()) {
      IMU.readAcceleration(aX, aY, aZ);
      float aSum = fabs(aX) + fabs(aY) + fabs(aZ);
      
      // 如果动作幅度够大，开始记录
      if (aSum >= accelerationThreshold) {
        samplesRead = 0; 
        // 把触发这一瞬间的数据作为第 0 个点
        modelSetInput((aX + 4.0) / 8.0, samplesRead * 6 + 0);
        modelSetInput((aY + 4.0) / 8.0, samplesRead * 6 + 1);
        modelSetInput((aZ + 4.0) / 8.0, samplesRead * 6 + 2);
        // 陀螺仪这里先填 0，等下面有数据了再真正读取
        modelSetInput(0.0, samplesRead * 6 + 3);
        modelSetInput(0.0, samplesRead * 6 + 4);
        modelSetInput(0.0, samplesRead * 6 + 5);
        samplesRead++;
      }
    }
    return; // 没触发或者刚触发，直接结束本次循环
  }

  // 2. 正在采集中
  if (samplesRead > 0 && samplesRead < numSamples) {
    if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
      IMU.readAcceleration(aX, aY, aZ);
      IMU.readGyroscope(gX, gY, gZ);

      modelSetInput((aX + 4.0) / 8.0, samplesRead * 6 + 0);
      modelSetInput((aY + 4.0) / 8.0, samplesRead * 6 + 1);
      modelSetInput((aZ + 4.0) / 8.0, samplesRead * 6 + 2);
      modelSetInput((gX + 2000.0) / 4000.0, samplesRead * 6 + 3);
      modelSetInput((gY + 2000.0) / 4000.0, samplesRead * 6 + 4);
      modelSetInput((gZ + 2000.0) / 4000.0, samplesRead * 6 + 5);

      samplesRead++;

      // 3. 采满 119 个点，开始推理
      if (samplesRead == numSamples) {
        if (modelRunInference()) {
          Serial.println("--- 识别结果 ---");
          int maxIndex = 0;
          float maxProb = 0.0;
          for (int i = 0; i < NUM_GESTURES; i++) {
            float prob = modelGetOutput(i); 
            Serial.print(GESTURES[i]);
            Serial.print(": ");
            Serial.println(prob, 4);
            
            if (prob > maxProb) {
              maxProb = prob;
              maxIndex = i;
            }
          }
          Serial.print("👉 预测动作: ");
          Serial.println(GESTURES[maxIndex]);
          Serial.println("-----------------");
        } else {
          Serial.println("推理失败!");
        }
        delay(100); // 给串口一点时间发完数据，防止卡死
      }
    }
  }
}