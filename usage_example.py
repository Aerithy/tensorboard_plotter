from plotter import load_tensorboard_data, plot_by_steps, plot_by_time

# 方法1: 使用主函数（最简单）
# 直接修改 log_dir 后运行
log_dir = './diff'  # 你的TensorBoard日志目录
data = load_tensorboard_data(log_dir)
plot_by_steps(data)
plot_by_time(data)

# 方法2: 自定义绘图
# 可以选择性地只绘制某些指标
filtered_data = {k: v for k, v in data.items() if 'loss' in k.lower()}
plot_by_steps(filtered_data, save_path='loss_by_steps.png')

# 方法3: 调整图片大小和样式
plot_by_steps(data, save_path='custom_plot.png', figsize=(16, 10))