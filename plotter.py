import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from tensorboard.backend.event_processing import event_accumulator
import seaborn as sns

# 设置中文字体和美化样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False  # 负号显示
sns.set_style("whitegrid")
sns.set_palette("husl")

def _find_event_files(path: str):
    """Recursively find TensorBoard event files under a path."""
    if not path or not os.path.exists(path):
        return []

    if os.path.isfile(path):
        return [path] if os.path.basename(path).startswith("events.out.tfevents") else []

    event_files: list[str] = []
    for root, _dirs, files in os.walk(path):
        for f in files:
            if f.startswith("events.out.tfevents"):
                event_files.append(os.path.join(root, f))

    # Stable order helps reproducibility.
    event_files.sort()
    return event_files


def load_tensorboard_data(log_dir):
    """
    从TensorBoard日志目录加载数据（支持目录递归、多event文件合并）

    Args:
        log_dir: TensorBoard日志文件所在目录、包含多次run的目录，或具体的event文件路径

    Returns:
        dict: {tag: {'steps': [], 'values': [], 'wall_time': []}}
    """
    event_files = _find_event_files(log_dir)
    if not event_files:
        return {}

    merged: dict[str, dict[str, list]] = {}

    # Each event file is treated as a run; we merge by tag.
    for event_file in event_files:
        try:
            ea = event_accumulator.EventAccumulator(
                event_file,
                size_guidance={
                    event_accumulator.SCALARS: 0,  # load all scalars
                },
            )
            ea.Reload()
        except Exception:
            # Skip unreadable / partially written event files.
            continue

        for tag in ea.Tags().get('scalars', []):
            events = ea.Scalars(tag)
            if not events:
                continue

            steps = [e.step for e in events]
            values = [e.value for e in events]
            wall_time = [e.wall_time for e in events]

            if tag not in merged:
                merged[tag] = {'steps': [], 'values': [], 'wall_time': []}

            merged[tag]['steps'].extend(steps)
            merged[tag]['values'].extend(values)
            merged[tag]['wall_time'].extend(wall_time)

    # Convert to numpy arrays and sort by step (then time) per tag.
    data: dict[str, dict[str, np.ndarray]] = {}
    for tag, v in merged.items():
        if not v['steps']:
            continue

        steps_arr = np.asarray(v['steps'], dtype=np.int64)
        values_arr = np.asarray(v['values'], dtype=np.float64)
        time_arr = np.asarray(v['wall_time'], dtype=np.float64)

        order = np.lexsort((time_arr, steps_arr))
        data[tag] = {
            'steps': steps_arr[order],
            'values': values_arr[order],
            'wall_time': time_arr[order],
        }

    return data

def plot_by_steps(data, save_path='plot_by_steps.png', figsize=(12, 8)):
    """
    按照steps维度绘制所有scalar数据
    
    Args:
        data: load_tensorboard_data返回的数据字典
        save_path: 保存图片的路径
        figsize: 图片大小
    """
    if not data:
        print("警告: 没有数据可绘制")
        return
    
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    
    # 使用更美观的颜色方案
    colors = sns.color_palette("husl", len(data))
    
    for idx, (tag, values) in enumerate(data.items()):
        ax.plot(values['steps'], values['values'], 
                label=tag, linewidth=2.5, alpha=0.8, 
                color=colors[idx], marker='o', markersize=4, 
                markevery=max(1, len(values['steps'])//20))
    
    ax.set_xlabel('Training Steps', fontsize=14, fontweight='bold')
    ax.set_ylabel('Value', fontsize=14, fontweight='bold')
    ax.set_title('TensorBoard Metrics by Steps', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 美化边框
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', facecolor='white')
    print(f"✓ 已保存图表: {save_path}")
    plt.show()

def plot_by_time(data, save_path='plot_by_time.png', figsize=(12, 8)):
    """
    按照相对时间(relative time)维度绘制所有scalar数据
    
    Args:
        data: load_tensorboard_data返回的数据字典
        save_path: 保存图片的路径
        figsize: 图片大小
    """
    if not data:
        print("警告: 没有数据可绘制")
        return
    
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    
    colors = sns.color_palette("husl", len(data))
    
    # 初始化默认时间单位
    time_unit = 'Minutes'
    
    for idx, (tag, values) in enumerate(data.items()):
        # 计算相对时间（从第一个事件开始的秒数）
        if len(values['wall_time']) == 0:
            continue
            
        relative_time = values['wall_time'] - values['wall_time'][0]
        
        # 转换为分钟或小时，根据总时长自动选择（只在第一次设置）
        if idx == 0 and len(relative_time) > 0:
            if relative_time[-1] > 3600:  # 超过1小时
                time_unit = 'Hours'
            else:
                time_unit = 'Minutes'
        
        # 根据时间单位转换
        if time_unit == 'Hours':
            relative_time = relative_time / 3600
        else:
            relative_time = relative_time / 60
        
        ax.plot(relative_time, values['values'], 
                label=tag, linewidth=2.5, alpha=0.8,
                color=colors[idx], marker='s', markersize=4,
                markevery=max(1, len(relative_time)//20))
    
    ax.set_xlabel(f'Relative Time ({time_unit})', fontsize=14, fontweight='bold')
    ax.set_ylabel('Value', fontsize=14, fontweight='bold')
    ax.set_title('TensorBoard Metrics by Relative Time', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 美化边框
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', facecolor='white')
    print(f"✓ 已保存图表: {save_path}")
    plt.show()


def main():
    """
    主函数：使用示例
    """
    # 修改为你的TensorBoard日志目录路径
    log_dir = './runs/experiment_name'  # 或者具体的event文件路径
    
    print(f"正在加载数据从: {log_dir}")
    data = load_tensorboard_data(log_dir)
    
    print(f"找到 {len(data)} 个scalar指标:")
    for tag in data.keys():
        print(f"  - {tag}")
    
    print("\n开始绘图...")
    plot_by_steps(data, save_path='tensorboard_by_steps.png')
    plot_by_time(data, save_path='tensorboard_by_time.png')
    
    print("\n✓ 完成！")


if __name__ == '__main__':
    main()