import matplotlib.pyplot as plt
import numpy as np

# 网络环境
networks = ["30Gb/s", "200Gb/s"]

# 时间数据（单位：分钟）
# 每个网络环境下分别是 [纯计算, 计算通信互相掩盖, 纯通信]
# 示例数据，请替换为你的实际统计
bar_data = {
    "30Gb/s": [18.01, 6.56, 18],
    "200Gb/s": [20.886, 3.684, 0],
}

# 柱状图参数
labels = ["Computation", "Overlaped All-Reduce", "Un-overlapped All-Reduce"]
colors = ["#4C72B0", "#55A868", "#C44E52"]  # 蓝、绿、红

fig, ax = plt.subplots(figsize=(7, 6), dpi=200)

bar_width = 0.6
x = np.arange(len(networks))

# Add left/right margin by shifting x and adjusting xlim
margin = 0.35
x_shifted = x + margin

# Calculate left and right limits for x-axis
left_lim = x_shifted[0] - bar_width / 2 - 0.3
right_lim = x_shifted[-1] + bar_width / 2 + 0.3
ax.set_xlim(left_lim, right_lim)

bottom = np.zeros(len(networks))
for i, (label, color) in enumerate(zip(labels, colors)):
    values = [bar_data[n][i] for n in networks]
    ax.bar(x_shifted, values, bar_width, bottom=bottom, label=label, color=color, edgecolor="white")
    bottom += values

# 美化
ax.set_xticks(x_shifted)
ax.set_xticklabels(networks, fontfamily="serif", fontsize=15)
ax.set_ylabel("Time (sec)", fontfamily="serif", fontsize=16)
ax.set_title("Training Time Breakdown by Network Bandwidth", fontfamily="serif", fontsize=18)
ax.legend(fontsize=13, frameon=True)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("bar_time_by_network.png", bbox_inches="tight", facecolor="white")
plt.show()
