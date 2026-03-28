import copy
import itertools
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

pre_scheduling = [2, 1, 1, 1, 4, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 1, 3, 3, 4, 4, 4, 4, 4, 2, 2, 21, 5, 17, 18, 3, 22, 10, 4, 30, 19, 15, 7, 20, 23, 8, 12, 16, 9, 13, 28, 11, 29, 1, 14, 25, 6, 26, 24, 27, 4, 4, 4, 5]  # 编码形式
add_trapped = 10
rg_num = 4  # 救援队伍数量
trapped_num = 30  # 受困点数量
shelter_num = 5  # 安置点数量
max_load = 20  # 救援队伍能力限制
w = 1  # 救援效率，即每救援一个受困者所需时间
learning_rate = 0.05  # 学习率，调整学习效益的速度

random.seed(3)
np.random.seed(1)

trp_pop = [random.randint(1,10) for _ in range(trapped_num)]  # 随机生成每个受困点人数
# trp_pop = [4, 5, 2, 7, 8, 3, 2, 2, 1, 7, 9, 5, 1, 4, 9, 9, 6, 5, 3, 2]
print("受困点待救人数为：",trp_pop)
x_coords = [random.randint(0,100) for _ in range(trapped_num+shelter_num)]  # 随机生成受困点与安置点坐标
y_coords = [random.randint(0,100) for _ in range(trapped_num+shelter_num)]
# print("x坐标", x_coords)
# print("y坐标", y_coords)
# x_coords = [33, 27, 3, 82, 33, 34, 24, 21, 39, 37, 80, 93, 47, 11, 77, 43, 85, 49, 64, 31, 22, 31, 60]
# y_coords = [35, 11, 70, 38, 0, 37, 73, 90, 39, 97, 65, 24, 52, 54, 76, 36, 55, 57, 20, 29, 39, 33, 5]


add_pop = [random.randint(1,10) for _ in range(add_trapped)]  # 随机生成新增受困点人数
print("新增受困点待救人数为：",add_pop)
add_x = [random.randint(0,100) for _ in range(add_trapped)]  # 随机生成新增受困点
add_y = [random.randint(0,100) for _ in range(add_trapped)]
print("新增受困点x坐标",add_x)
print("新增受困点y坐标",add_y)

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


# 更新 x_coords 和 y_coords 以包含新增的任务点:接在原任务点后面，最后面仍是安置点
insert_index = trapped_num
x_coords[insert_index:insert_index] = add_x
y_coords[insert_index:insert_index] = add_y
trp_pop += add_pop  # 更新trp_pop以包含新增受困人数

dist = cal_dist(x_coords, y_coords)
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

def bef_encounter(sol, rescue_time=200):  # 计算偶遇发生前各队伍救援情况
    decode_sol = decode(sol)  # 解码
    total_rescued = 0
    rescued_points = [[] for _ in range(rg_num)]  # 记录每支队伍已经救援的受困点集
    total_rescued_per_team = [0] * rg_num  # 记录每支队伍已救援的人数
    team_positions = []  # 记录调整时刻每支队伍的位置
    team_times = []  # 记录调整时刻每支队伍的时间（不是所有队伍能立即调整
    team_loads = []  # 记录调整时刻每支队伍的负载

    for team_index, team_tasks in enumerate(decode_sol[:rg_num]):  # 遍历每支队伍的任务列表
        current_time = 0
        current_load = 0
        start_pos = trapped_num + add_trapped + decode_sol[rg_num][decode_sol.index(team_tasks)] - 1  # 初始出发位置
        for i, task in enumerate(team_tasks):
            end_pos = task - 1  # 当前任务位置
            travel_time = dist[start_pos, end_pos]  # 单程时间
            efficiency = w * math.exp(-learning_rate * total_rescued_per_team[team_index])
            rescue_duration = efficiency * trp_pop[task - 1]  # 学习效应后的救援时间
            # rescue_duration = w * trp_pop[task - 1]  # 计算救援时间
            task_time = travel_time + rescue_duration  # 总任务时间

            if current_load + trp_pop[task - 1] <= max_load:  # 若当前负载不超过max_load
                if current_time + task_time <= rescue_time:
                   total_rescued += trp_pop[task - 1]
                   current_time += task_time
                   current_load += trp_pop[task - 1]
                   start_pos = end_pos  # 更新出发位置为当前任务位置
                   rescued_points[decode_sol.index(team_tasks)].append(task)  # 记录救援的受困点
                   total_rescued_per_team[team_index] += trp_pop[task - 1]  # 更新已救援人数
                else:
                    break
            else:  # 若当前负载超过 max_load，返回出发安置点,即使超过rescue_time
                return_time = dist[start_pos, trapped_num + add_trapped + decode_sol[rg_num][decode_sol.index(team_tasks)] - 1]
                start_pos = trapped_num + add_trapped + decode_sol[rg_num][decode_sol.index(team_tasks)] - 1  # 更新出发位置为安置点
                current_load = 0
                current_time += return_time
                if current_time + dist[start_pos, task - 1] + rescue_duration <= rescue_time:  # 返回后继续服务当前任务点
                   total_rescued += trp_pop[task - 1]
                   current_time += dist[start_pos, task - 1] + rescue_duration
                   current_load += trp_pop[task - 1]
                   start_pos = end_pos  # 更新出发位置为当前任务位置
                   rescued_points[decode_sol.index(team_tasks)].append(task)  # 记录救援的受困点
                   total_rescued_per_team[team_index] += trp_pop[task - 1]  # 更新已救援人数
                else:
                     break

        if current_time < rescue_time:  # 如果时间未达到 rescue_time，则队伍继续前往下一个任务点
            remaining_time = rescue_time - current_time
            progress = remaining_time / dist[start_pos, task - 1]  # 队伍在路上，计算当前位置
            # print(progress)
            if progress < 1:
                x_start, y_start = x_coords[start_pos], y_coords[start_pos]
                x_end, y_end = x_coords[task - 1], y_coords[task - 1]
                x_pos = int(x_start + progress * (x_end - x_start))  # 仅保留整数部分
                y_pos = int(y_start + progress * (y_end - y_start))
                start_pos = (x_pos, y_pos)
                current_time = rescue_time
            else:  # 若progress大于1，即剩余时间足够到达下一个任务点但无法完全完成救援，队伍仍需完成救援
                start_pos = (x_coords[task - 1], y_coords[task - 1])
                #current_time += dist[start_pos, task - 1] + w * trp_pop[task - 1]
                current_time += np.sqrt((start_pos[0] - x_coords[task - 1]) ** 2 + (
                    start_pos[1] - y_coords[task - 1]) ** 2) + efficiency * trp_pop[task - 1]
                current_load += trp_pop[task - 1]
                rescued_points[decode_sol.index(team_tasks)].append(task)  # 记录救援的受困点
                total_rescued_per_team[team_index] += trp_pop[task - 1]  # 更新已救援人数
        else:  # 如果时间达到rescue_time,仅有一种情况，即满载返回安置点
            start_pos = (x_coords[start_pos], y_coords[start_pos])

        team_positions.append(start_pos)
        team_times.append(current_time)
        team_loads.append(current_load)

    print("当前位置：", team_positions)
    print("当前时间：", team_times)
    print("当前载重：", team_loads)

    return total_rescued, rescued_points, team_positions, team_times, team_loads

decode_sol = decode(pre_scheduling)
print("预调度方案：",decode_sol)

total_rescued, rescued_points, team_positions, team_times, team_loads = bef_encounter(pre_scheduling)
print("总救援人数:", total_rescued)
for i, points in enumerate(rescued_points):
    print(f"队伍 {i+1} 已救援的受困点:", points)

def unrescued_tasks(plan, rescued): # 根据预计划和已救援来统计未救援受困点
    all_rescued_points = set(sum(rescued, []))
    all_trapped_points = plan[:4]
    unrescued_points_set = set(sum(all_trapped_points, [])) - all_rescued_points
    unrescued_points = [[] for _ in range(rg_num)]

    for point in unrescued_points_set:
        for i in range(rg_num):
            if point in plan[i]:
                unrescued_points[i].append(point)

    return unrescued_points

unrescued_points = unrescued_tasks(decode_sol, rescued_points)
for i, points in enumerate(unrescued_points):
    print(f"队伍 {i+1} 未救援的受困点:", points)

def assign_tasks(position, add, start_index=0):  # 新增start_index参数表示新增点起始索引
    distance_dict = {i: [] for i in range(rg_num)}
    for i, point in enumerate(add):
        for j, pos in enumerate(position):
            # 计算到新增受困点坐标（插入位置是trapped_num + start_index + i）
            current_add_idx = trapped_num + start_index + i
            distance = np.sqrt((pos[0] - x_coords[current_add_idx])**2 + (pos[1] - y_coords[current_add_idx])**2)
            distance_dict[j].append((distance, i))

    assigned_points = [[] for _ in range(rg_num)]
    for i, point in enumerate(add):
        min_distance = float('inf')
        closest_team = -1
        current_add_idx = trapped_num + start_index + i
        for j, pos in enumerate(position):
            distance = np.sqrt((pos[0] - x_coords[current_add_idx])**2 + (pos[1] - y_coords[current_add_idx])**2)
            if distance < min_distance:
                min_distance = distance
                closest_team = j
        # 受困点编号从1开始，所以+1
        assigned_points[closest_team].append(current_add_idx + 1)
    return assigned_points


def assign_tasks(position, add, start_index=0, k=rg_num):  # 新增start_index参数表示新增点起始索引，k是救援队伍数量
    # 提取新增救援点的坐标
    add_coords = []
    for i, point in enumerate(add):
        current_add_idx = trapped_num + start_index + i
        add_coords.append((x_coords[current_add_idx], y_coords[current_add_idx]))

    add_coords = np.array(add_coords)

    # 将救援队伍的位置转换为 NumPy 数组
    team_positions = np.array([pos for pos in position])

    # 使用 K-means 聚类
    try:
        kmeans = KMeans(n_clusters=k, init=team_positions, n_init=1)  # 使用救援队伍的位置作为初始聚类中心
        kmeans.fit(add_coords)
    except:
        # 如果救援队伍数量超过新增点数量，直接分配到所有队伍
        kmeans = KMeans(n_clusters=min(k, len(add)), init='k-means++')
        kmeans.fit(add_coords)

    # 获取每个新增点的分配情况
    assigned_points = [[] for _ in range(k)]
    for i, label in enumerate(kmeans.labels_):
        assigned_points[label].append(trapped_num + start_index + i + 1)  # 受困点编号从1开始

    return assigned_points

assigned_points = assign_tasks(team_positions,add_x[:3],start_index=0)
for i, points in enumerate(assigned_points):
    print(f"队伍 {i+1} 新增的受困点:", points)

# 合并未救援受困点与新增受困点形成当前任务集
new_tasks = [a + b for a, b in itertools.zip_longest(unrescued_points, assigned_points, fillvalue=[])]
for i, points in enumerate(new_tasks):
    print(f"队伍 {i+1} 当前任务：", points)
shelter_list = decode_sol[-1]
new_tasks.append(shelter_list)
# print(new_tasks)

def adj_team(new_tasks, rescue_time):  # 对每支队伍的当前任务集进行调整计算
    total_rescued = 0
    rescued_points = [[] for _ in range(rg_num)]  # 记录每支队伍已经救援的受困点集
    total_rescued_per_team = [0] * rg_num  # 记录每支队伍已救援的人数
    new_positions = []  # 记录下一次调整时刻每支队伍的位置
    new_times = []  # 记录下一次调整时刻每支队伍的时间（不是所有队伍能立即调整
    new_loads = []  # 记录下一次调整时刻每支队伍的负载

    for team_index, team_tasks in enumerate(new_tasks[:rg_num]):  # 遍历每支队伍的任务列表
        current_time = team_times[new_tasks.index(team_tasks)]
        current_load = team_loads[new_tasks.index(team_tasks)]
        start_pos = team_positions[new_tasks.index(team_tasks)]  # 初始出发位置
        for i, task in enumerate(team_tasks):
            end_pos = task - 1  # 当前任务位置
            travel_time = np.sqrt((start_pos[0] - x_coords[end_pos]) ** 2 + (
                    start_pos[1] - y_coords[end_pos]) ** 2)
            efficiency = w * math.exp(-learning_rate * total_rescued_per_team[team_index])
            rescue_duration = efficiency * trp_pop[task - 1]  # 学习效应后的救援时间
            # rescue_duration = w * trp_pop[task - 1]  # 计算救援时间
            task_time = travel_time + rescue_duration  # 总任务时间

            if current_load + trp_pop[task - 1] <= max_load:
                if current_time + task_time <= rescue_time:
                    total_rescued += trp_pop[task - 1]
                    current_time += task_time
                    current_load += trp_pop[task - 1]
                    start_pos = (x_coords[end_pos],y_coords[end_pos])  # 更新出发位置为当前任务位置
                    rescued_points[new_tasks.index(team_tasks)].append(task)  # 记录救援的受困点
                    total_rescued_per_team[team_index] += trp_pop[task - 1]  # 更新已救援人数
                else:
                    break
            else:
                # 如果当前负载超过 max_load，返回出发安置点
                return_time = np.sqrt((start_pos[0] - x_coords[trapped_num + add_trapped + new_tasks[rg_num][new_tasks.index(team_tasks)] - 1]) ** 2 + (
                    start_pos[1] - y_coords[trapped_num + add_trapped + new_tasks[rg_num][new_tasks.index(team_tasks)] - 1]) ** 2)
                start_pos = (x_coords[trapped_num + add_trapped + new_tasks[rg_num][new_tasks.index(team_tasks)] - 1],
                             y_coords[trapped_num + add_trapped + new_tasks[rg_num][new_tasks.index(team_tasks)] - 1])# 更新出发位置为安置点
                current_load = 0
                current_time += return_time
                if current_time + np.sqrt((start_pos[0] - x_coords[task - 1]) ** 2 + (
                    start_pos[1] - y_coords[task - 1]) ** 2) + rescue_duration <= rescue_time:
                    total_rescued += trp_pop[task - 1]
                    current_time += np.sqrt((start_pos[0] - x_coords[task - 1]) ** 2 + (
                    start_pos[1] - y_coords[task - 1]) ** 2) + rescue_duration
                    current_load += trp_pop[task - 1]
                    start_pos = (x_coords[end_pos],y_coords[end_pos])  # 更新出发位置为当前任务位置
                    rescued_points[new_tasks.index(team_tasks)].append(task)  # 记录救援的受困点
                    total_rescued_per_team[team_index] += trp_pop[task - 1]  # 更新已救援人数
                else:
                    break

        if current_time < rescue_time:  # 如果时间未达到 rescue_time，则队伍继续前往下一个任务点
            remaining_time = rescue_time - current_time
            progress = remaining_time / np.sqrt((start_pos[0] - x_coords[task - 1]) ** 2 + (
                    start_pos[1] - y_coords[task - 1]) ** 2)  # 队伍在路上，计算当前位置
            # print(progress)  # 若progress为inf,是因为在rescue_time内，队伍已完成全部任务
            if progress < 1:
                x_start, y_start = start_pos[0], start_pos[1]
                x_end, y_end = x_coords[task - 1], y_coords[task - 1]
                x_pos = int(x_start + progress * (x_end - x_start))  # 仅保留整数部分
                y_pos = int(y_start + progress * (y_end - y_start))
                start_pos = (x_pos, y_pos)
                current_time = rescue_time
            else:  # 若progress大于1，即剩余时间足够到达下一个任务点但无法完全完成救援，队伍仍需完成救援
                start_pos = (x_coords[task - 1], y_coords[task - 1])
                current_time += np.sqrt((start_pos[0] - x_coords[task - 1]) ** 2 + (
                    start_pos[1] - y_coords[task - 1]) ** 2) + efficiency * trp_pop[task - 1]
                current_load += trp_pop[task - 1]
                # rescued_points[new_tasks.index(team_tasks)].append(task)  # 记录救援的受困点
                # total_rescued_per_team[team_index] += trp_pop[task - 1]  # 更新已救援人数
        else:  # 如果时间达到rescue_time,仅有一种情况，即满载返回安置点
            start_pos = start_pos

        new_positions.append(start_pos)
        new_times.append(current_time)
        new_loads.append(current_load)

    return total_rescued, rescued_points, new_positions, new_times, new_loads

def destroy_operator(sol):  # 基于new_task，生成邻域解
    destroyed_sol = sol.copy()
    # 仅对前四个元素里的每个元素内部进行随机打乱
    for sublist in destroyed_sol[:rg_num]:
        random.shuffle(sublist)
    return destroyed_sol

def destroy_operator1(sol):  # 基于new_task，生成邻域解
    destroyed_sol = sol.copy()
    # 将前rg_num个元素中的所有元素收集到一个列表中
    elements = []
    for sublist in destroyed_sol[:rg_num]:
        elements.extend(sublist)
    # 打乱所有元素
    random.shuffle(elements)
    # 将打乱后的元素重新分配到前rg_num个元素中
    # 首先确定每个元素的长度
    lengths = [len(sublist) for sublist in destroyed_sol[:rg_num]]
    # 确保每个元素至少有一个元素
    if sum(lengths) > rg_num:
        # 如果总元素数大于rg_num，则可以随机分配
        # 首先给每个元素分配一个元素
        for i in range(rg_num):
            destroyed_sol[i] = [elements.pop(0)]
        # 然后将剩余的元素随机分配到各个元素中
        for element in elements:
            random_index = random.randint(0, rg_num - 1)
            destroyed_sol[random_index].append(element)
    else:
        # 如果总元素数小于或等于rg_num，则直接分配
        index = 0
        for i in range(rg_num):
            if index < len(elements):
                destroyed_sol[i] = [elements[index]]
                index += 1
            else:
                destroyed_sol[i] = []
    # 对于剩下的元素，保持不变
    for i in range(rg_num, len(destroyed_sol)):
        destroyed_sol[i] = sol[i]
    return destroyed_sol

def repair_operator(destroyed_sol):
    repaired_sol = destroyed_sol.copy()
    return repaired_sol

def LNS(sol, time, max_iter=1000):
    # 初始解
    current_solution = sol
    current_obj_value,_,_,_,_ = adj_team(sol,time)
    # 初始化最优解及其目标函数值
    best_solution = copy.deepcopy(current_solution)
    best_obj_value = current_obj_value
    best_obj_values = [0 for _ in range(max_iter)]  # 用于记录每次迭代的最优目标值
    # 迭代搜索，生成邻域解
    for i in range(max_iter):
        destroyed_sol = destroy_operator(current_solution)
        neighbor = repair_operator(destroyed_sol)
        neighbor_obj_value, _,_,_,_= adj_team(neighbor,time)
        # print("邻域解",neighbor,"邻域值",neighbor_obj_value)
        # 更新当前解和最优解
        if neighbor_obj_value > current_obj_value:
            current_solution = copy.deepcopy(neighbor)
            current_obj_value = neighbor_obj_value
        # print("当前解",current_solution,"当前值",current_obj_value)
        # 更新最优解
        if neighbor_obj_value > best_obj_value:
            best_solution = copy.deepcopy(neighbor)
            best_obj_value = neighbor_obj_value
        best_obj_values[i] = best_obj_value  # 记录本次迭代的最优目标值
        # print("最优解",best_solution,"最优值",best_obj_value)
    # 绘制收敛曲线
    plt.plot(range(1, len(best_obj_values) + 1), best_obj_values)
    plt.xlabel('Iteration')
    plt.ylabel('Best Objective Value')
    plt.title('Convergence Curve')
    plt.show()

    return best_solution, best_obj_value

best_solution, best_obj_value = LNS(new_tasks,255)
print("最优解：", best_solution)
print("最优目标函数值：", best_obj_value)

total_rescued1, rescued_points1, team_positions1, team_times1, team_loads1 = adj_team(best_solution,255)
print("总救援人数:", total_rescued1)
for i, points in enumerate(rescued_points1):
    print(f"队伍 {i+1} 已救援的受困点:", points)
print("当前位置：", team_positions1)
print("当前时间", team_times1)
print("当前载重", team_loads1)

unrescued_points1 = unrescued_tasks(new_tasks, rescued_points1)
for i, points in enumerate(unrescued_points1):
    print(f"队伍 {i+1} 未救援的受困点:", points)

assigned_points1 = assign_tasks(team_positions,add_x[3:8],start_index=3)
for i, points in enumerate(assigned_points1):
    print(f"队伍 {i+1} 新增的受困点:", points)

# 合并未救援受困点与新增受困点形成当前任务集
new_tasks = [a + b for a, b in itertools.zip_longest(unrescued_points1, assigned_points1, fillvalue=[])]
for i, points in enumerate(new_tasks):
    print(f"队伍 {i+1} 当前任务：", points)
shelter_list = decode_sol[-1]
new_tasks.append(shelter_list)

best_solution, best_obj_value = LNS(new_tasks,310)
print("最优解：", best_solution)
print("最优目标函数值：", best_obj_value)

total_rescued2, rescued_points2, team_positions2, team_times2, team_loads2 = adj_team(best_solution,310)
print("总救援人数:", total_rescued2)
for i, points in enumerate(rescued_points2):
    print(f"队伍 {i+1} 已救援的受困点:", points)
print("当前位置：", team_positions2)
print("当前时间", team_times2)
print("当前载重", team_loads2)

unrescued_points2 = unrescued_tasks(new_tasks, rescued_points2)
for i, points in enumerate(unrescued_points2):
    print(f"队伍 {i+1} 未救援的受困点:", points)

assigned_points2 = assign_tasks(team_positions,add_x[8:10],start_index=8)
for i, points in enumerate(assigned_points2):
    print(f"队伍 {i+1} 新增的受困点:", points)

# 合并未救援受困点与新增受困点形成当前任务集
new_tasks = [a + b for a, b in itertools.zip_longest(unrescued_points2, assigned_points2, fillvalue=[])]
for i, points in enumerate(new_tasks):
    print(f"队伍 {i+1} 当前任务：", points)
shelter_list = decode_sol[-1]
new_tasks.append(shelter_list)

best_solution, best_obj_value = LNS(new_tasks,360)
print("最优解：", best_solution)
print("最优目标函数值：", best_obj_value)

total_rescued3, rescued_points3, team_positions3, team_times3, team_loads3 = adj_team(best_solution,360)
print("总救援人数:", total_rescued3)
for i, points in enumerate(rescued_points3):
    print(f"队伍 {i+1} 已救援的受困点:", points)
print("当前位置：", team_positions3)
print("当前时间", team_times3)
print("当前载重", team_loads3)

# unrescued_points3 = unrescued_tasks(new_tasks, rescued_points3)
# for i, points in enumerate(unrescued_points3):
#     print(f"队伍 {i+1} 未救援的受困点:", points)
#
# assigned_points3 = assign_tasks(team_positions,add_x[9:10],start_index=9)
# for i, points in enumerate(assigned_points2):
#     print(f"队伍 {i+1} 新增的受困点:", points)
#
# # 合并未救援受困点与新增受困点形成当前任务集
# new_tasks = [a + b for a, b in itertools.zip_longest(unrescued_points3, assigned_points3, fillvalue=[])]
# for i, points in enumerate(new_tasks):
#     print(f"队伍 {i+1} 当前任务：", points)
# shelter_list = decode_sol[-1]
# new_tasks.append(shelter_list)
#
# best_solution, best_obj_value = LNS(new_tasks,360)
# print("最优解：", best_solution)
# print("最优目标函数值：", best_obj_value)
#
# total_rescued4, rescued_points4, team_positions4, team_times4, team_loads4 = adj_team(best_solution,360)
# print("总救援人数:", total_rescued4)
# for i, points in enumerate(rescued_points4):
#     print(f"队伍 {i+1} 已救援的受困点:", points)
# print("当前位置：", team_positions4)
# print("当前时间", team_times4)
# print("当前载重", team_loads4)

# unrescued_points4 = unrescued_tasks(new_tasks, rescued_points4)
# for i, points in enumerate(unrescued_points4):
#     print(f"队伍 {i+1} 未救援的受困点:", points)
#
# assigned_points4 = assign_tasks(team_positions,add_x[8:10],start_index=8)
# for i, points in enumerate(assigned_points4):
#     print(f"队伍 {i+1} 新增的受困点:", points)
#
# # 合并未救援受困点与新增受困点形成当前任务集
# new_tasks = [a + b for a, b in itertools.zip_longest(unrescued_points4, assigned_points4, fillvalue=[])]
# for i, points in enumerate(new_tasks):
#     print(f"队伍 {i+1} 当前任务：", points)
# shelter_list = decode_sol[-1]
# new_tasks.append(shelter_list)
#
# best_solution, best_obj_value = LNS(new_tasks,360)
# print("最优解：", best_solution)
# print("最优目标函数值：", best_obj_value)
#
# total_rescued5, rescued_points5, team_positions5, team_times5, team_loads5 = adj_team(best_solution,360)
# print("总救援人数:", total_rescued5)
# for i, points in enumerate(rescued_points5):
#     print(f"队伍 {i+1} 已救援的受困点:", points)
# print("当前位置：", team_positions5)
# print("当前时间", team_times5)
# print("当前载重", team_loads5)