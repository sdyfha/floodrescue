import random
import numpy as np
import matplotlib.pyplot as plt

trapped_num = 20  # 受困点数量
shelter_num = 3  # 安置点数量
rg_num = 4  # 救援队伍数量
max_load = 20  # 救援队伍能力限制
rescue_time = 180  # 救援时间范围
w = 0.5  # 救援效率，即每救援一个受困者所需时间

max_iterations = 500  # 迭代次数

random.seed(4)

trp_pop = [random.randint(1,10) for _ in range(trapped_num)]  # 随机生成每个受困点人数
print("受困点待救人数为：",trp_pop)
x_coords = [random.randint(0,100) for _ in range(trapped_num+shelter_num)]  # 随机生成受困点与安置点坐标
y_coords = [random.randint(0,100) for _ in range(trapped_num+shelter_num)]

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

def cal_fitness(initial_sol): # 目标函数是一定时间内救援人数最大化
    decode_sol = decode(initial_sol)
    total_rescued = 0
    rescued_points = [[] for _ in range(rg_num)]  # 记录每支队伍已经救援的受困点集

    for team_tasks in decode_sol[:rg_num]:  # 遍历每支队伍的任务列表
        current_time = 0
        current_load = 0
        start_pos = trapped_num + decode_sol[rg_num][decode_sol.index(team_tasks)] - 1  # 初始出发位置
        for i, task in enumerate(team_tasks):
            end_pos = task - 1  # 当前任务位置
            travel_time = dist[start_pos, end_pos]  # 单程时间
            rescue_duration = w * trp_pop[task - 1]  # 计算救援时间
            task_time = travel_time + rescue_duration  # 总任务时间

            if current_load + trp_pop[task - 1] <= max_load:
                if current_time + task_time <= rescue_time:
                   total_rescued += trp_pop[task - 1]
                   current_time += task_time
                   current_load += trp_pop[task - 1]
                   start_pos = end_pos  # 更新出发位置为当前任务位置
                   rescued_points[decode_sol.index(team_tasks)].append(task)  # 记录救援的受困点
                else:
                    break
            else:
                 # 如果当前负载超过 max_load，返回出发安置点
                return_time = dist[start_pos, trapped_num + decode_sol[rg_num][decode_sol.index(team_tasks)] - 1]
                start_pos = trapped_num + decode_sol[rg_num][decode_sol.index(team_tasks)] - 1  # 更新出发位置为安置点
                current_load = 0
                current_time += return_time
                if current_time + dist[start_pos, task-1] + rescue_duration <= rescue_time:
                   total_rescued += trp_pop[task - 1]
                   current_time += dist[start_pos, task-1] + rescue_duration
                   current_load += trp_pop[task - 1]
                   start_pos = end_pos  # 更新出发位置为当前任务位置
                   rescued_points[decode_sol.index(team_tasks)].append(task)  # 记录救援的受困点
                else:
                     break

    return total_rescued, rescued_points

# total_rescued, rescued_points = cal_fitness(decode_sol)
# print("总救援人数:", total_rescued)
# for i, points in enumerate(rescued_points):
#     print(f"队伍 {i+1} 已经救援的受困点集:", points)

def greedy_randomize_construction():
    # 第二段：受困点的救援顺序
    middle_list = random.sample(range(1, trapped_num + 1), trapped_num)
    # 第三段：救援队伍与安置点的匹配关系
    final_list = [random.randint(1, shelter_num) for _ in range(rg_num)]
    # 第一段：受困点与救援队伍的匹配关系
    first_list = []
    for trapped_point in range(trapped_num):
        # 统计每个救援队伍当前已分配的受困点数量,尽量使每个救援队伍分配到的受困点数量相对均衡(贪心)
        assigned_counts = [sum(1 for tp in first_list if tp == rg) for rg in range(1, rg_num + 1)]
        min_assigned_rg = random.choice(
            [rg for rg, count in enumerate(assigned_counts, start=1) if count == min(assigned_counts)])
        # 有一定概率打破这种最小分配的选择，增加一些随机性
        if random.random() < 0.5:
            selected_rg = random.randint(1, rg_num)
        else:
            selected_rg = min_assigned_rg
        first_list.append(selected_rg)
    # remaining_trapped_points = list(range(trapped_num))
    # while remaining_trapped_points:
    #     trapped_point = random.choice(remaining_trapped_points)
    #     # 考虑距离因素,按距离分配受困点与救援队伍（贪心）
    #     nearest_rg = None
    #     min_distance = float('inf')
    #     for rg in range(1,rg_num+1):
    #         distance = dist[trapped_point, trapped_num+final_list[rg-1]-1]
    #         if distance < min_distance:
    #             min_distance = distance
    #             nearest_rg = rg
    #     # 有一定概率不选择最近的救援队伍以增加随机性
    #     if random.random() < 0.7:
    #         selected_rg = random.randint(1, rg_num)
    #     else:
    #         selected_rg = nearest_rg
    #     first_list.append(selected_rg)
    #     remaining_trapped_points.remove(trapped_point)

    return first_list + middle_list + final_list

initial_solution = greedy_randomize_construction()
print('初始解为：',initial_solution)

def local_search(sol):
    new_sol = sol.copy()
    # 第一段：随机选择两个不同的受困点，交换它们所对应的救援队伍//随机选一段，反转
    i, j = random.sample(range(trapped_num), 2)
    new_sol[i], new_sol[j] = new_sol[j], new_sol[i]
    # v = random.randint(0, trapped_num - 2)
    # k = random.randint(v + 1, trapped_num - 1)
    # new_sol[v:k + 1] = reversed(new_sol[v:k + 1])
    # 第二段：随机选择一个区间，将该区间内的受困点救援顺序反转
    start = random.randint(trapped_num, trapped_num*2 - 2)
    end = random.randint(start + 1, trapped_num*2 - 1)
    new_sol[start:end + 1] = reversed(new_sol[start:end + 1])
    # 第三段：随机选择一个队伍，将出发安置点换成任一个//随机选择两个，交换
    # v = random.randint(trapped_num*2, trapped_num*2 + rg_num - 1)
    # if random.random() < 0.5:
    #     new_sol[v] = random.randint(1,shelter_num)
    v, k = random.sample(range(rg_num), 2)
    new_sol[v + trapped_num*2], new_sol[k + trapped_num*2] = new_sol[k + trapped_num*2], new_sol[v + trapped_num*2]
    return new_sol

# new_solution = local_search(initial_solution)
# print("邻域解为：",new_solution)

def grasp():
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

best_solution, best_value = grasp()
print("最优解为：",best_solution)
print("最优值为：", best_value)

task_seq = decode(best_solution)
print("各队伍救援任务序列：",task_seq)

_, rescued_points = cal_fitness(best_solution)
for i, points in enumerate(rescued_points):
     # print(f"队伍 {i+1} 已经救援的受困点集:", points)
     print(f"队伍{i+1} 救援任务序列：", task_cutting(points))


