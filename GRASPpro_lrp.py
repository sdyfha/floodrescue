import random
import numpy as np
import matplotlib.pyplot as plt

trapped_num = 30  # 受困点数量
shelter_num = 3  # 安置点数量
rg_num = 4  # 救援队伍数量
max_load = 20  # 救援队伍能力限制
rescue_time = 300  # 救援时间范围
w = 0.5  # 救援效率，即每救援一个受困者所需时间
epsilon = 2  # 设置允许的最大安置点数量

max_iterations = 1000  # 迭代次数

random.seed(3)

trp_pop = [random.randint(1,10) for _ in range(trapped_num)]  # 随机生成每个受困点人数
# trp_pop = [4, 5, 2, 7, 8, 3, 2, 2, 1, 7, 9, 5, 1, 4, 9, 9, 6, 5, 3, 2]
print("受困点待救人数为：",trp_pop)
x_coords = [random.randint(0,100) for _ in range(trapped_num+shelter_num)]  # 随机生成受困点与安置点坐标
y_coords = [random.randint(0,100) for _ in range(trapped_num+shelter_num)]
# print("x坐标", x_coords)
# print("y坐标", y_coords)
# x_coords = [33, 27, 3, 82, 33, 34, 24, 21, 39, 37, 80, 93, 47, 11, 77, 43, 85, 49, 64, 31, 22, 31, 60]
# y_coords = [35, 11, 70, 38, 0, 37, 73, 90, 39, 97, 65, 24, 52, 54, 76, 36, 55, 57, 20, 29, 39, 33, 5]

# 计算距离矩阵-->时间矩阵
def cal_dist(x_coords, y_coords):
    num_points = len(x_coords)
    dist = np.zeros((num_points, num_points))
    for i in range(num_points):
        for j in range(i, num_points):
            distance = np.sqrt((x_coords[i] - x_coords[j]) ** 2 + (y_coords[i] - y_coords[j]) ** 2)
            distance = round(distance)
            dist[i, j] = distance
            dist[j, i] = distance
    return dist

dist  = cal_dist(x_coords, y_coords)
# print("距离矩阵:",dist)

def decode(sol):
    list1 = []  # 每支队伍的任务列表
    list2 = []
    list3 = []
    list4 = []

    for i in range(trapped_num):
        if sol[i] == 1:
            list1.append(sol[i+trapped_num])
        elif sol[i] == 2:
            list2.append(sol[i+trapped_num])
        elif sol[i] == 3:
            list3.append(sol[i+trapped_num])
        elif sol[i] == 4:
            list4.append(sol[i+trapped_num])

    list5 = sol[trapped_num*2 : trapped_num*2+rg_num]  # 救援队伍的往返安置点

    return list1,list2,list3,list4,list5

# decode_sol = decode(initial_sol)
# print("解码后的初始解为：",decode_sol)

def task_cutting(tasks):  # 根据能力限制对每支队伍的任务进行分割
    result = []
    current_sublist = []
    current_load = 0
    for task in tasks:
        if current_load + trp_pop[task-1] <= max_load:
            current_sublist.append(task)
            current_load += trp_pop[task-1]
        else:
            result.append(current_sublist)
            current_sublist = [task]
            current_load = trp_pop[task-1]
    if current_sublist:
        result.append(current_sublist)
    return result

# result = task_cutting(decode_sol[0])
# print("队伍1分割后的任务为：",result)

def cal_fitness(sol):
    total_rescued = 0
    used_shelters = set()
    rescued_points = [[] for _ in range(rg_num)]  # 记录每支队伍救援的受困点集

    for team_index, team_tasks in enumerate(sol[:rg_num]):  # 遍历每支队伍的任务列表
        current_time = 0
        current_load = 0
        start_pos = trapped_num + sol[rg_num][team_index] - 1  # 初始出发位置
        used_shelters.add(sol[rg_num][team_index])  # 添加当前使用的安置点

        for task in team_tasks:
            end_pos = task - 1  # 当前任务位置
            travel_time = dist[start_pos, end_pos]  # 单程时间
            rescue_duration = w * trp_pop[task - 1]  # 救援时间
            task_time = travel_time + rescue_duration  # 总任务时间

            if current_load + trp_pop[task - 1] <= max_load:
                if current_time + task_time <= rescue_time:
                    total_rescued += trp_pop[task - 1]
                    current_time += task_time
                    current_load += trp_pop[task - 1]
                    start_pos = end_pos  # 更新出发位置为当前任务位置
                    rescued_points[team_index].append(task)  # 记录救援的受困点
                else:
                    break
            else:
                # 如果当前负载超过 max_load，返回出发安置点
                return_time = dist[start_pos, trapped_num + sol[rg_num][team_index] - 1]
                start_pos = trapped_num + sol[rg_num][team_index] - 1  # 更新出发位置为安置点
                current_load = 0
                current_time += return_time
                if current_time + dist[start_pos, task - 1] + rescue_duration <= rescue_time:
                    total_rescued += trp_pop[task - 1]
                    current_time += dist[start_pos, task - 1] + rescue_duration
                    current_load += trp_pop[task - 1]
                    start_pos = end_pos  # 更新出发位置为当前任务位置
                    rescued_points[team_index].append(task)  # 记录救援的受困点
                else:
                    break

    num_used_shelters = len(used_shelters)  # 计算使用的安置点数量
    return total_rescued, num_used_shelters, rescued_points

# total_rescued, rescued_points = cal_fitness(decode_sol)
# print("总救援人数:", total_rescued)
# for i, points in enumerate(rescued_points):
#     print(f"队伍 {i+1} 已经救援的受困点集:", points)

def greedy_randomize_construction(lm=0.2):  # 不从原始编码开始构造，直接构造解码后的解
    initial_sol = [[] for _ in range(rg_num)]
    location_points = []
    current_times = [0] * rg_num

    for _ in range(rg_num):  # 随机安置点
        location_points.append(random.randint(1, shelter_num))

    # 创建受困点
    trapped_points = list(range(1, trapped_num + 1))
    random.shuffle(trapped_points)  # 随机受困点的顺序

    # 分配受困点到救援队伍
    for i in range(rg_num):
        first_point = random.choice(list(trapped_points))  # 随机选择第一个受困点
        initial_sol[i].append(first_point)
        trapped_points.remove(first_point)
        current_times[i] = dist[location_points[i],first_point-1] + w * trp_pop[first_point-1]
    # 初始化候选节点列表
    candidates = trapped_points.copy()
    while candidates:  # 后续节点选择
        team_index = current_times.index(min(current_times))   # 选择当前时间最小的队伍作为下一个选择节点的队伍
        F_values = []  # 计算候选节点的增量加权成本F
        for point in candidates:
            last_point = initial_sol[team_index][-1]
            travel_cost = dist[last_point-1, point-1]
            min_travel_cost = min(dist[last_point-1, p-1] for p in candidates)
            max_rescue_count = max(trp_pop)
            F = lm*travel_cost/min_travel_cost + (1-lm)/max_rescue_count - trp_pop[point-1]
            F_values.append((point, F))
        # 根据F值创建受限候选列表（RCL）
        Fmin = min(F_values, key=lambda x: x[1])[1]
        Fmax = max(F_values, key=lambda x: x[1])[1]
        a = 0.5  # 根据需要调整a的值
        RCL = [point for point, F in F_values if Fmin <= F <= Fmin + a * (Fmax - Fmin)]
        # 从RCL中随机选择一个节点
        selected_point = random.choice(RCL)
        # 将选中的节点添加到队伍路线中
        initial_sol[team_index].append(selected_point)
        # 更新当前时间和救援人数
        last_point = initial_sol[team_index][-2]
        current_times[team_index] += dist[last_point-1, selected_point-1]+w * trp_pop[selected_point-1]
        # 更新候选节点列表
        candidates.remove(selected_point)

    return initial_sol + [location_points]

initial_solution = greedy_randomize_construction()
print('初始解1为：',initial_solution)

def local_search(sol):
    new_sol = sol.copy()
    for i in range(4):  # 随机翻转
        start = random.randint(0, len(new_sol[i]) - 1)
        end = random.randint(start + 1, len(new_sol[i]))
        new_sol[i][start:end] = reversed(new_sol[i][start:end])
    last_team = new_sol[-1]
    if last_team:  # 确保最后一个元素非空
        team_idx = random.randint(0, len(last_team) - 1)
        last_team[team_idx] = random.randint(1,shelter_num)
    return new_sol

new_solution = local_search(initial_solution)
print("邻域解1为：",new_solution)

def grasp1():
    best_sol = None
    best_value = float('-inf')
    best_values = []  # 添加一个列表来保存每次迭代的最优解
    for _ in range(max_iterations):
        candidate_solution = greedy_randomize_construction()
        local_optimized_solution = local_search(candidate_solution)
        value,_ = cal_fitness(local_optimized_solution)
        if value > best_value:
            best_value = value
            best_sol = local_optimized_solution
        best_values.append(best_value)  # 将当前最优解值添加到收敛曲线列表中
    # 绘制收敛曲线
    plt.plot(best_values)
    plt.xlabel('Iteration')
    plt.ylabel('Best Value')
    plt.title('Convergence Curve')
    plt.show()
    return best_sol, best_value

def grasp(epsilon):
    best_sol = None
    best_value = float('-inf')
    best_values = []  # 保存每次迭代的最优解值
    for _ in range(max_iterations):
        candidate_solution = greedy_randomize_construction()
        local_optimized_solution = local_search(candidate_solution)
        value, num_shelters, _ = cal_fitness(local_optimized_solution)

        # 检查是否满足安置点数量约束
        if num_shelters <= epsilon and value > best_value:
            best_value = value
            best_sol = local_optimized_solution

        best_values.append(best_value)  # 将当前最优解值添加到收敛曲线列表中

    # 绘制收敛曲线
    plt.plot(best_values)
    plt.xlabel('Iteration')
    plt.ylabel('Best Value')
    plt.title('Convergence Curve')
    plt.show()

    return best_sol, best_value

best_solution, best_value = grasp(epsilon)
print("最优解为：", best_solution)
print("最优值为：", best_value)

# 输出各队伍的救援任务序列
_, _, rescued_points = cal_fitness(best_solution)
for i, points in enumerate(rescued_points):
    print(f"队伍 {i+1} 救援任务序列：", task_cutting(points))

def plot_rescue_paths(task_seq, x_coords, y_coords, trapped_num, shelter_num):

    # 定义不同救援队伍的颜色
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan']
    # 绘制安置点（使用正方形标记）
    for i in range(shelter_num):
        plt.plot(x_coords[trapped_num + i], y_coords[trapped_num + i], 's', color='black', markersize=10, label=f'Shelter' if i == 0 else "_nolegend_")
    # 绘制各救援队伍的路径
    for i, team_tasks in enumerate(task_seq[:rg_num]):
        if not team_tasks:
            continue  # 如果某队伍没有任务，则跳过
        # 获取该队伍的安置点
        shelter_index = task_seq[rg_num][i] - 1
        shelter_x, shelter_y = x_coords[trapped_num + shelter_index], y_coords[trapped_num + shelter_index]
        # 绘制从安置点出发的路径
        plt.plot(shelter_x, shelter_y, 'o', color=colors[i % len(colors)], markersize=8, label=f'Team {i + 1}')
        # 处理多行程路径
        current_load = 0
        current_x, current_y = shelter_x, shelter_y
        for task in team_tasks:
            task_x, task_y = x_coords[task - 1], y_coords[task - 1]
            load = trp_pop[task - 1]
            # 如果当前负载加上任务负载超过最大负载，则返回安置点
            if current_load + load > max_load:
                # 返回安置点
                plt.plot([current_x, shelter_x], [current_y, shelter_y], color=colors[i % len(colors)], linestyle='--')
                current_x, current_y = shelter_x, shelter_y
                current_load = 0
            # 前往任务点
            plt.plot([current_x, task_x], [current_y, task_y], color=colors[i % len(colors)], linestyle='-')
            plt.plot(task_x, task_y, 'o', color=colors[i % len(colors)], markersize=6)
            current_x, current_y = task_x, task_y
            current_load += load
        # 最后返回安置点
        plt.plot([current_x, shelter_x], [current_y, shelter_y], color=colors[i % len(colors)], linestyle='--')

    # 添加图例和标签
    plt.legend()
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Rescue Paths of Different Teams')
    plt.grid(True)
    plt.show()

# 解码最优解并绘制路径图
task_seq = tuple(best_solution)
print("各队伍救援任务序列：", task_seq)

# 绘制救援路径图
plot_rescue_paths(task_seq, x_coords, y_coords, trapped_num, shelter_num)
