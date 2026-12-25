#!/usr/bin/env python3
import serial as pyserial
import serial.tools.list_ports
import time
import threading
import serial
import config

# 目标设备指纹: FT232 USB转串口模块 (lsusb 中显示为 ID 0403:6001)
TARGET_VID = 0x0403
TARGET_PID = 0x6001


def find_target_port():
    """
    方案一: 自动查找目标 FT232 设备对应的端口号。
    通过 VID/PID 指纹匹配, 不依赖动态分配的 /dev/ttyUSBx 编号,
    无论重启、换USB口, 只要设备插着就能找到。
    """
    for port in serial.tools.list_ports.comports():
        if port.vid == TARGET_VID and port.pid == TARGET_PID:
            config.log.logger.info('found target device, port: {}'.format(port.device))
            return port.device
    return None


# 夹爪行程（RG75-300 = 75mm；RG52-050 改成 52）
GRIPPER_STROKE_MM = 75.0


def crc16_modbus(data):
    """Modbus-RTU CRC16，返回 (低字节, 高字节)。"""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFF, (crc >> 8) & 0xFF


def gap_to_pos(gap_mm, stroke_mm=GRIPPER_STROKE_MM):
    """开口(mm) -> 位置值(0~255)：0=完全张开，255=完全闭合。"""
    gap_mm = max(0.0, min(float(stroke_mm), float(gap_mm)))
    return int(round(255.0 * (1.0 - gap_mm / float(stroke_mm))))


class serialdemo(threading.Thread):
    def __init__(self):
        super().__init__(name="visualConnect")
        self.ser = None
        self.count = 0
        print("PySerial version:", pyserial.VERSION)  # 这里应该输出版本号

        # 方案一: 动态查找 FT232 端口, 替代原来写死的 '/dev/ttyUSB6'
        port = find_target_port()
        if port is None:
            msg = ('FT232 device (VID=0x0403, PID=0x6001) not found, '
                   'please check the USB connection')
            config.log.logger.info(msg)
            raise RuntimeError(msg)

        self.ser = pyserial.Serial(port, baudrate=115200, bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE, timeout=1)
        self.ser.reset_input_buffer()

    #夹爪使能1
    def WriteHoldingRegistersk1(self):

        data =[0x09,0x10,0x03,0xE8,0x00,0x01,0x02,0x00,0x00,0xE5,0xB8]
        self.ser.write(bytes(data))  # 发送数据

        while True:
            try:
                self.ser.write(bytes(data))
                line = self.ser.read(self.ser.in_waiting)
                if line==bytes([0x09,0x10,0x03,0xE8,0x00,0x01,0x80,0xF1]):
                    config.log.logger.info('recv data:{}'.format(line))
                    return True
                else:
                    self.ser.write(bytes(data))
                    config.log.logger.info('recv data error:{}'.format(line))
                    return False
            except Exception as e:
                config.log.logger.info('modifyOutput error:{}'.format(str(e)))
                break
            # 检查内容
        return False

    #夹爪使能2
    def WriteHoldingRegistersk2(self):
        data =[0x09,0x10,0x03,0xE8,0x00,0x01,0x02,0x00,0x01,0x24,0x78]
        self.ser.write(bytes(data))  # 发送数据

        while True:
            try:
                line = self.ser.read(self.ser.in_waiting)
                if line==bytes([0x09,0x10,0x03,0xE8,0x00,0x01,0x80,0xF1]):
                    config.log.logger.info('recv data:{}'.format(data))
                    return True
                else:
                    config.log.logger.info('recv data:{}'.format(data))
                    return False
            except Exception as e:
                config.log.logger.info('modifyOutput error:{}'.format(str(e)))
                break
            # 检查内容
        return False

    #下发目标位置（0x03E8 起 3 个寄存器：控制 0x0009 / 位置 / 速度力 0xFFFF）
    def _write_pos(self, pos, retry=3):
        pos = max(0, min(255, int(pos)))
        data = [0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06,
                0x00, 0x09, pos, 0x00, 0xFF, 0xFF]
        lo, hi = crc16_modbus(bytes(data))
        data += [lo, hi]
        for _ in range(retry):
            try:
                self.ser.reset_input_buffer()
                self.ser.write(bytes(data))
                line = self.ser.read(8)
                if len(line) == 8 and line[0] == 0x09 and line[1] == 0x10:
                    l2, h2 = crc16_modbus(line[:6])
                    if line[6] == l2 and line[7] == h2:
                        config.log.logger.info('recv data:{}'.format(data))
                        return True
                config.log.logger.info('recv data error:{}'.format(line))
            except Exception as e:
                config.log.logger.info('modifyOutput error:{}'.format(str(e)))
                time.sleep(0.05)
        return False

    #关闭夹爪（默认夹到 15mm 开口）
    def WriteHoldingRegistersg(self, gap_mm=10):
        """关闭夹爪，可指定目标开口。
        用法：
            self.serialdemo.WriteHoldingRegistersg()        # 默认夹到 10mm 开口
            self.serialdemo.WriteHoldingRegistersg(60)      # 夹到 60mm 开口（夹 60mm 纱锭）
        参数：
            gap_mm: 两指之间的目标开口 0~75mm（RG75-300 行程 75）
                    夹物体时建议比物体尺寸再小 2~3mm，便于稳定检测到"夹到"
        报文：
            09 10 03E8 0003 06 0009 <pos>00 FFFF <CRC>
        """
        return self._write_pos(gap_to_pos(gap_mm))

    #打开夹爪（默认开到 75mm 开口）
    def WriteHoldingRegistersk(self, gap_mm=75.0):
        """打开夹爪，可指定目标开口。
        用法：
            self.serialdemo.WriteHoldingRegistersk()        # 默认开到 75mm（最大）
            self.serialdemo.WriteHoldingRegistersk(70)      # 开到 70mm 开口
        参数：
            gap_mm: 两指之间的目标开口 0~75mm（RG75-300 行程 75）
        报文：
            09 10 03E8 0003 06 0009 <pos>00 FFFF <CRC>
        """
        return self._write_pos(gap_to_pos(gap_mm))

        #finally:
         #   if self.ser is not None:
          #      self.ser.close()  # 关闭串口

