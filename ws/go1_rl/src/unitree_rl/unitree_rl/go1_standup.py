import numpy as np
import time
import math
from unitree_legged_sdk import unitree_legged_sdk as sdk

PI = 3.141592653589

class Custom:
    def __init__(self, level):
        self.safe = sdk.Safety(sdk.LeggedType.Go1)
        self.udp = sdk.UDP(level, 8090, "192.168.123.10", 8007)
        self.cmd = sdk.LowCmd()
        self.state = sdk.LowState()
        self.time_consume = 0
        self.motiontime = 0
        self.rate_count = 0
        self.dt = 0.002  # 0.001~0.01

        self.posCmd = np.zeros((4, 3))
        self.P_STIFF = 80.0
        self.posStiffCmd = np.full((4, 3), self.P_STIFF)
        self.init_pos = np.zeros((4, 3))

        self.Fuse = np.array([[-0.02, 1.3, -2.8], [-0.02, 1.3, -2.8], [-0.02, 1.3, -2.8], [-0.02, 1.3, -2.8]])
        self.Tachi = np.array([[-0.27, 0.8, -1.6], [-0.27, 0.8, -1.6], [-0.27, 0.8, -1.6], [-0.27, 0.8, -1.6]])

        self.udp.InitCmdData(self.cmd)

    def UDPRecv(self):
        self.udp.Recv()

    def UDPSend(self):
        self.udp.Send()

    def RobotControl(self):
        self.motiontime += 2
        self.udp.GetRecv(self.state)

        pos = self.get_position()

        if self.motiontime < 500:
            self.init_pos = self.get_position()
            if self.motiontime % 100 == 0:
                print("init pos: ", self.init_pos)
        else:
            if self.motiontime < 1000:
                self.posCmd = self.init_pos.copy()
            elif self.motiontime < 11000:
                self.rate_count += 2
                rate = self.rate_count / 10000.0
                self.posCmd = self.positionCurve(self.init_pos, self.Fuse, rate)
            elif self.motiontime < 11100:
                self.rate_count = 0
            elif self.motiontime < 21100:
                self.rate_count += 2
                rate = self.rate_count / 10000.0
                self.posCmd = self.positionCurve(self.Fuse, self.Tachi, rate)
            else:
                print("end move")

            if self.motiontime % 100 == 0:
                print("current pos: ", pos)
                print("command pos: ", self.posCmd)

            self.set_position(self.posCmd)
            self.set_posStiffness(self.posStiffCmd)

        self.udp.SetSend(self.cmd)

    def set_position(self, position):
        self.cmd.motorCmd[sdk.FR_0].q = position[0][0]
        self.cmd.motorCmd[sdk.FR_1].q = position[0][1]
        self.cmd.motorCmd[sdk.FR_2].q = position[0][2]
        self.cmd.motorCmd[sdk.FL_0].q = position[1][0]
        self.cmd.motorCmd[sdk.FL_1].q = position[1][1]
        self.cmd.motorCmd[sdk.FL_2].q = position[1][2]
        self.cmd.motorCmd[sdk.RR_0].q = position[2][0]
        self.cmd.motorCmd[sdk.RR_1].q = position[2][1]
        self.cmd.motorCmd[sdk.RR_2].q = position[2][2]
        self.cmd.motorCmd[sdk.RL_0].q = position[3][0]
        self.cmd.motorCmd[sdk.RL_1].q = position[3][1]
        self.cmd.motorCmd[sdk.RL_2].q = position[3][2]

    def set_posStiffness(self, posS):
        self.cmd.motorCmd[sdk.FR_0].Kp = posS[0][0]
        self.cmd.motorCmd[sdk.FR_1].Kp = posS[0][1]
        self.cmd.motorCmd[sdk.FR_2].Kp = posS[0][2]
        self.cmd.motorCmd[sdk.FL_0].Kp = posS[1][0]
        self.cmd.motorCmd[sdk.FL_1].Kp = posS[1][1]
        self.cmd.motorCmd[sdk.FL_2].Kp = posS[1][2]
        self.cmd.motorCmd[sdk.RR_0].Kp = posS[2][0]
        self.cmd.motorCmd[sdk.RR_1].Kp = posS[2][1]
        self.cmd.motorCmd[sdk.RR_2].Kp = posS[2][2]
        self.cmd.motorCmd[sdk.RL_0].Kp = posS[3][0]
        self.cmd.motorCmd[sdk.RL_1].Kp = posS[3][1]
        self.cmd.motorCmd[sdk.RL_2].Kp = posS[3][2]

    def get_position(self):
        self.udp.GetRecv(self.state)
        position = np.zeros((4, 3))
        position[0][0] = self.state.motorState[sdk.FR_0].q
        position[0][1] = self.state.motorState[sdk.FR_1].q
        position[0][2] = self.state.motorState[sdk.FR_2].q
        position[1][0] = self.state.motorState[sdk.FL_0].q
        position[1][1] = self.state.motorState[sdk.FL_1].q
        position[1][2] = self.state.motorState[sdk.FL_2].q
        position[2][0] = self.state.motorState[sdk.RR_0].q
        position[2][1] = self.state.motorState[sdk.RR_1].q
        position[2][2] = self.state.motorState[sdk.RR_2].q
        position[3][0] = self.state.motorState[sdk.RL_0].q
        position[3][1] = self.state.motorState[sdk.RL_1].q
        position[3][2] = self.state.motorState[sdk.RL_2].q
        return position

    @staticmethod
    def jointCurveInterpolation(initPos, targetPos, rate):
        rate = min(max(rate, 0.0), 1.0)
        theta = (1 + math.cos(rate * PI)) / 2
        p = initPos * theta + targetPos * (1 - theta)
        return p

    def positionCurve(self, initPosition, targetPosition, rate):
        position = np.zeros((4, 3))
        for i in range(4):
            for j in range(3):
                position[i][j] = self.jointCurveInterpolation(initPosition[i][j], targetPosition[i][j], rate)
        return position

    @staticmethod
    def printPosition(Pos):
        for i in range(4):
            for j in range(3):
                print(f"{Pos[i][j]:.6f}", end=", ")
        print()

    @staticmethod
    def substitution(Pos0, Pos1):
        np.copyto(Pos0, Pos1)

def main():
    print("Communication level is set to LOW-level.")
    print("WARNING: Make sure the robot is hung up.")
    input("Press Enter to continue...")

    custom = Custom(sdk.LOWLEVEL)

    loop_control = sdk.LoopFunc("control_loop", custom.dt, custom.RobotControl)
    loop_udpSend = sdk.LoopFunc("udp_send", custom.dt, 3, custom.UDPSend)
    loop_udpRecv = sdk.LoopFunc("udp_recv", custom.dt, 3, custom.UDPRecv)

    loop_udpSend.start()
    loop_udpRecv.start()
    loop_control.start()

    while True:
        time.sleep(10)

if __name__ == "__main__":
    main()
