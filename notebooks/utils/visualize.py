import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation

def visualize_joints(batch):
    # pos : [Frame, Joint, XYZ]
    pos = batch['pos'][0]  # shape (T, 75, 3)
    T, num_joints, _ = pos.shape

    # 만약 pos가 torch.Tensor이면 numpy로 변환 (matplotlib/numpy 연산 호환)
    if hasattr(pos, "detach"):
        pos_np = pos.detach().cpu().numpy()
    else:
        pos_np = np.array(pos)

    # 범위 -1~1로 normalization (혹시 -1~1이 이미 아니라면 정상화, 아니면 이 부분 생략 가능)
    # 아래 코드는 혹시 scaling이 안되어있을때만 반영, 실제로 -1~1로 보장되어있으면 그대로 둬도 됨
    # pos_np = np.clip(pos_np, -1, 1)  # 실제 정규화 범위 확인 후 필요시 사용

    # 3D 애니메이션 영상 만들기: 프레임마다 joint 위치를 그림
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter([], [], [], c='b', label='Joints')

    # 각 축의 고정 min/max를 -1~1로 설정 (애니메이션 중 일관성 있게)
    x_min, x_max = -2, 2
    y_min, y_max = -2, 2
    z_min, z_max = -2, 2

    def init():
        # 각 축을 -1~1로 고정
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_zlim([z_min, z_max])
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("Joint positions over time\n(Range: -1~1)")
        return sc,

    def update(frame_idx):
        ax.clear()
        joint_xyz = pos_np[frame_idx]
        ax.scatter(joint_xyz[:,0], joint_xyz[:,1], joint_xyz[:,2], c='b')
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_zlim([z_min, z_max])
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"Frame {frame_idx} - Joint positions (-1~1)")
        return sc,

    ani = animation.FuncAnimation(fig, update, frames=T, init_func=init, interval=50, blit=False)

    # 주피터에서는 아래 한줄로 애니메이션 영상 표시
    from IPython.display import HTML, display
    plt.close(fig)
    display(HTML(ani.to_jshtml()))

    # 원하는 경우 mp4로 저장하려면 아래 코드 사용 (ffmpeg 필요)
    # ani.save("joints_animation.mp4", writer="ffmpeg", fps=20)

    # Joint 움직임 궤적 예시: 0번 관절의 XYZ(t)그리기 (이 부분은 그대로 영상/그래프로 유지)
    joint_id = 0
    plt.figure(figsize=(10,4))
    plt.plot(pos_np[:,joint_id,0], label='X')
    plt.plot(pos_np[:,joint_id,1], label='Y')
    plt.plot(pos_np[:,joint_id,2], label='Z')
    plt.title(f"Joint #{joint_id} position over time\n(Range: -1~1)")
    plt.xlabel("Frame")
    plt.ylabel("Coord")
    plt.ylim(-1, 1)
    plt.legend()
    plt.show()
