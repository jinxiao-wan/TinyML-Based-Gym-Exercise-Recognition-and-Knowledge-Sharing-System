import asyncio
from bleak import BleakScanner, BleakClient

# 这里的 UUID 必须和 Arduino 代码里的特征值一致
CHARACTERISTIC_UUID = "19B10001-E8F2-537E-4F6C-D104768A1214"

def notification_handler(sender, data):
    # 收到数据后解码并打印
    decoded_data = data.decode("utf-8")
    print(decoded_data)
    # 写入文件
    with open("data.csv", "a") as f:
        f.write(decoded_data + "\n")


async def main():
    print("正在扫描蓝牙设备...")
    devices = await BleakScanner.discover()

    target_device = None
    for d in devices:
        if d.name == "Nano33_Sensor":
            target_device = d
            break

    if not target_device:
        print("未找到名为 'Nano33_Sensor' 的板子！请检查板子是否通电。")
        return

    print(f"找到设备！开始连接...")

    async with BleakClient(target_device) as client:
        print("连接成功！正在接收数据... (按 Ctrl+C 停止)")

        # 写入 CSV 表头
        with open("data.csv", "w") as f:
            f.write("aX,aY,aZ,gX,gY,gZ\n")

        # 订阅数据通知
        await client.start_notify(CHARACTERISTIC_UUID, notification_handler)

        # 持续接收 60 秒 (你可以自己改时间)
        await asyncio.sleep(60)

        await client.stop_notify(CHARACTERISTIC_UUID)
        print("采集结束，数据已保存到 data.csv")


if __name__ == "__main__":
    asyncio.run(main())