import math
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
learning_rate = 0.05  # 学习率，调整学习效益的速度

pop_size = 50  # 种群大小
generations = 1000  # 迭代次数
crossover_rate = 0.6  # 交叉概率
mutation_rate = 0.1  # 变异概率
elite_size = 2  # 精英保留数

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

# 生成初始解：第一段为受困点与救援队伍的匹配关系，第二段为受困点的救援顺序，第三段为救援队伍与安置点的匹配关系
def initial_sol():
    first_list= [random.randint(1,rg_num) for _ in range(trapped_num)]
    middle_list = random.sample(range(1, trapped_num+1), trapped_num)
    final_list = [random.randint(1,shelter_num) for _ in range(rg_num)]
    return   first_list + middle_list + final_list

# initial_sol = initial_sol()
# print('初始解为',initial_sol)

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

def cal_fitness(individual):
    decode_sol = decode(individual)
    total_rescued = 0
    used_shelters = set()
    rescued_points = [[] for _ in range(rg_num)]  # 记录每支队伍救援的受困点集合
    total_rescued_per_team = [0] * rg_num  # 记录每支队伍已救援的人数

    for team_index, team_tasks in enumerate(decode_sol[:rg_num]):  # 遍历每支队伍的任务列表
        current_time = 0
        current_load = 0
        start_pos = trapped_num + decode_sol[rg_num][team_index] - 1  # 初始出发位置
        used_shelters.add(decode_sol[rg_num][team_index])  # 添加当前使用的安置点

        for task in team_tasks:
            end_pos = task - 1  # 当前任务位置
            travel_time = dist[start_pos, end_pos]  # 单程时间
            efficiency = w * math.exp(-learning_rate * total_rescued_per_team[team_index])
            rescue_duration = efficiency * trp_pop[task - 1]  # 学习效应后的救援时间
            # rescue_duration = w * trp_pop[task - 1]  # 救援时间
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
                return_time = dist[start_pos, trapped_num + decode_sol[rg_num][team_index] - 1]
                start_pos = trapped_num + decode_sol[rg_num][team_index] - 1  # 更新出发位置为安置点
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

def initialize_population(pop_size):  # 种群初始化
    population = []
    for _ in range(pop_size):
        individual = initial_sol()
        population.append(individual)
    return population

def selection(population, fitness_values):
    # 过滤掉无效的适应度值
    valid_indices = [i for i, fitness in enumerate(fitness_values) if fitness != -float("inf")]
    if not valid_indices:
        raise ValueError("No valid individuals in the population. Consider increasing epsilon or population size.")

    total_fitness = sum(fitness_values[i] for i in valid_indices)
    pick = random.uniform(0, total_fitness)
    current = 0
    for i in valid_indices:
        current += fitness_values[i]
        if current > pick:
            return population[i]
    return population[random.choice(valid_indices)]  # 如果未选择到，随机选择一个有效个体

def crossover(parent1, parent2, crossover_rate):  # 分段交叉
    if random.random() < crossover_rate:  # 判断是否执行交叉操作
        # 第一段交叉（单点交叉）
        point1 = random.randint(1, trapped_num - 1)
        child1_first = parent1[:point1] + parent2[point1:trapped_num]
        child2_first = parent2[:point1] + parent1[point1:trapped_num]

        # 第二段交叉（使用PMX:部分匹配交叉）
        point2 = random.randint(trapped_num, trapped_num*2 - 1)
        child1_second = pmx_cross(parent1[trapped_num:trapped_num*2], parent2[trapped_num:trapped_num*2], point2 - trapped_num)
        child2_second = pmx_cross(parent2[trapped_num:trapped_num*2], parent1[trapped_num:trapped_num*2], point2 - trapped_num)

        # 第三段交叉（单点）
        point3 = random.randint(trapped_num*2, trapped_num*2 + rg_num - 1)
        child1_final = parent1[trapped_num*2:trapped_num*2 + rg_num][:point3 - trapped_num*2] + parent2[trapped_num*2:trapped_num*2 + rg_num][point3 - trapped_num*2:]
        child2_final = parent2[trapped_num*2:trapped_num*2 + rg_num][:point3 - trapped_num*2] + parent1[trapped_num*2:trapped_num*2 + rg_num][point3 - trapped_num*2:]

        return child1_first + child1_second + child1_final, child2_first + child2_second + child2_final

    else:
        return parent1[:], parent2[:]    # 如果不执行交叉操作，直接将父代复制到子代

def pmx_cross(seq1, seq2, point):
    child = seq1[:]
    for i in range(point):
        if seq2[i] not in child:
            pos = i
            while point <= pos < len(seq2) and seq2[pos] != seq1[i]:
                pos += 1
            child[pos] = seq2[i]
    return child

def mutation(individual, mutation_rate):  # 变异算子
    # 第一段变异
    if random.random() < mutation_rate:
        idx = random.randint(0, trapped_num - 1)
        individual[idx] = random.randint(1, rg_num)

    # 第二段变异
    if random.random() < mutation_rate:
        idx = random.randint(trapped_num, trapped_num*2 - 1)
        swap_idx = idx if idx == trapped_num else idx - 1
        individual[idx], individual[swap_idx] = individual[swap_idx], individual[idx]

    # 第三段变异
    if random.random() < mutation_rate:
        idx = random.randint(trapped_num*2, trapped_num*2 + rg_num - 1)
        individual[idx] = random.randint(1, shelter_num)

    return individual

# parent1 = initial_sol()
# parent2 = initial_sol()
# child1, child2 = crossover(parent1, parent2, crossover_rate)
# mutated_child1 = mutation(child1, mutation_rate)
# mutated_child2 = mutation(child2, mutation_rate)
#
# print("Parent 1:", parent1)
# print("Parent 2:", parent2)
# print("Child 1:", child1)
# print("Child 2:", child2)
# print("Mutated Child 1:", mutated_child1)
# print("Mutated Child 2:", mutated_child2)

def GA(pop_size, generations, epsilon):
    population = initialize_population(pop_size)
    best_fitness_curve = []  # 用于记录每一代的最佳适应度值

    for generation in range(generations):
        # 计算适应度值
        fitness_values = []
        rescued_points_list = []  # 用于存储每代种群的救援任务分配
        for individual in population:
            total_rescued, num_used_shelters, rescued_points = cal_fitness(individual)
            if num_used_shelters <= epsilon:  # 只有满足约束条件的解才被考虑
                fitness_values.append(total_rescued)
                rescued_points_list.append(rescued_points)
            else:
                fitness_values.append(-float("inf"))  # 不满足约束条件的解赋予极低的适应度值
                rescued_points_list.append([])

        # 检查是否有有效个体
        if all(f == -float("inf") for f in fitness_values):
            raise ValueError("No valid individuals in the population. Consider increasing epsilon or population size.")

        # 精英保留策略
        elite_indices = sorted(range(len(fitness_values)), key=lambda i: fitness_values[i], reverse=True)[:elite_size]
        elites = [population[i] for i in elite_indices]

        new_population = elites.copy()  # 先将精英个体加入新一代种群

        while len(new_population) < pop_size:
            parent1 = selection(population, fitness_values)
            parent2 = selection(population, fitness_values)
            child1, child2 = crossover(parent1, parent2, crossover_rate)
            child1 = mutation(child1, mutation_rate)
            child2 = mutation(child2, mutation_rate)
            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

        # 记录当前代的最佳适应度值
        best_fitness = max(fitness_values)
        best_fitness_curve.append(best_fitness)

    # 返回最终的最优解
    fitness_values = []
    rescued_points_list = []
    for individual in population:
        total_rescued, num_used_shelters, rescued_points = cal_fitness(individual)
        if num_used_shelters <= epsilon:
            fitness_values.append(total_rescued)
            rescued_points_list.append(rescued_points)
        else:
            fitness_values.append(-float("inf"))
            rescued_points_list.append([])

    best_index = fitness_values.index(max(fitness_values))
    best_individual = population[best_index]
    best_rescued_points = rescued_points_list[best_index]

    # 绘制适应度曲线
    plt.plot(range(1, generations + 1), best_fitness_curve)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness (Total Rescued People)")
    plt.title("Fitness Curve")
    plt.show()

    return best_individual, max(fitness_values), best_rescued_points

best_individual, best_fitness, best_rescued_points = GA(pop_size, generations, epsilon)

print(f"Best Individual: {best_individual}")
print(f"Best Fitness (Total Rescued People): {best_fitness}")

task_seq = decode(best_individual)
print("各队伍救援任务序列：",task_seq)

print("Best Rescued Points Allocation:")
for i, points in enumerate(best_rescued_points):
    print(f"Team {i+1}: {points}")

def plot_rescue_paths(task_seq, x_coords, y_coords, trapped_num, shelter_num):
    # 定义不同救援队伍的颜色
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan']
    # 绘制安置点
    for i in range(trapped_num, trapped_num + shelter_num):
        plt.plot(x_coords[i], y_coords[i], 's', color='black', markersize=10, label=f'Shelter' if i == trapped_num else None)
    # 绘制各救援队伍的路径
    for i, team_tasks in enumerate(task_seq[:rg_num]):
        if not team_tasks:
            continue  # 如果某队伍没有任务，则跳过
        # 获取该队伍的安置点
        shelter_index = task_seq[rg_num][i] - 1
        shelter_x, shelter_y = x_coords[trapped_num + shelter_index], y_coords[trapped_num + shelter_index]
        # 绘制从安置点出发的路径
        plt.plot([shelter_x], [shelter_y], 'o', color=colors[i % len(colors)], markersize=8, label=f'Team {i + 1}')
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

plot_rescue_paths(task_seq, x_coords, y_coords, trapped_num, shelter_num)