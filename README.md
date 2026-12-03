# 工业机器人二维视觉缺陷诊断与安全复检定位 Agent

基于VLM、LangGraph、RAG与MuJoCo UR5e的工业缺陷诊断与安全复检系统

[![离线回归测试](https://github.com/xuhongjin666/embodied-ai-robot-inspection-agent/actions/workflows/offline-tests.yml/badge.svg)](https://github.com/xuhongjin666/embodied-ai-robot-inspection-agent/actions/workflows/offline-tests.yml)

一个面向工业划痕场景的纯软件原型。系统读取零件图片，由多模态模型生成结构化视觉判断，再通过LangGraph完成安全路由、维修手册检索和工具调度。一般疑似划痕进入UR5e连续复检分支；严重划痕触发代码级安全门控，机械臂保持原位并生成停机诊断。

系统将多模态感知、确定性安全规则、几何标定、轨迹规划、执行反馈和有限重试组织成可追踪的状态流。大模型负责感知与任务建议，机械臂动作仍由代码规则审批。

![UR5e沿划痕中心线复检](docs/assets/ur5e_scan.gif)

## 三种演示场景

| 场景 | 视觉结论 | 流程分支 | 机械臂行为 |
| --- | --- | --- | --- |
| 无划痕 | 未发现缺陷 | 正常通过 | 保持原位，不执行复检 |
| 一般疑似划痕 | 需要近距离确认 | 连续复检 | 提取中心线并沿轨迹扫描 |
| 严重划痕 | 存在较高质量风险 | 安全诊断 | 锁定机械臂并检索维修手册 |

网页端支持上传自己的PNG/JPG图片。上传图片只替换感知输入，不会自动执行；用户仍需在对话框输入“开始检测”。

## 系统流程

![系统流程：从视觉感知到机械臂复检](docs/assets/system_flow.svg)

## 关键实现

1. VLM输出经过Pydantic Schema校验，只能生成规定动作和归一化二维坐标；三维坐标由后端标定模块计算。
2. 同一多模态模型通过第二组提示词复核首轮结论；这是二次推理检查，不作为独立模型投票。模型建议不能绕过代码级安全门控。
3. 划痕中心线优先使用形态学骨架与8邻域图搜索；骨架断裂时自动切换到PCA主方向与截面质心法。
4. 路径按累计弧长重采样，减少速度不均；机器人后续点使用上一点关节角热启动。
5. UR5e逆解同时约束位置与姿态，轨迹采用三次平滑步进，并检查定位误差、关节速度、雅可比奇异值和姿态漂移。
6. 工具失败或最大路径误差超过1 mm时进入LangGraph反思节点；重试次数受限，严重缺陷分支禁止移动。
7. FAISS+TF-IDF在8条本地手册片段上提供轻量检索基线，命中文档与Agent报告一起保留。
8. Streamlit对话层区分“普通追问”和“执行检测”，输入退出不会再触发VLM或机械臂工具。

## 当前离线结果

以下数据来自内置合成图片和MuJoCo数值仿真，不调用DeepSeek，因此可重复：

| 指标 | 结果 |
| --- | ---: |
| 三场景规则路由 | 3/3通过 |
| 严重缺陷安全门控 | 成功阻止移动 |
| 手册检索回归 | 8条手册片段中Top-1命中`[DOC-001]` |
| 一般划痕中心线长度 | 约63.30 px |
| 扫描点数 / 平均间距 | 9 / 约7.91 px |
| 扫描路径RMSE | 约0.104 mm |
| 最大位置误差 | 约0.185 mm |
| 最大关节速度 | 约0.192 rad/s |
| 最大姿态漂移 | 约0.063° |
| 最小平移雅可比奇异值 | 约0.2586 |

![划痕中心线与扫描点](docs/assets/repairable_scan_path.png)

## 技术栈

- Python 3.12（代码兼容Python 3.10+）
- LangGraph、DeepSeek API、Pydantic
- OpenCV、NumPy、Pillow
- FAISS、TF-IDF
- MuJoCo、官方UR5e模型
- Streamlit

## 目录结构

```text
industrial_robot_agent/
├─ app.py                  # Streamlit网页入口
├─ main.py                 # 命令行入口
├─ conversation.py         # 操作员对话Agent
├─ vlm_perception.py       # 多模态感知与JSON Schema
├─ visual_review.py        # Agent视觉二次复核
├─ agent.py                # LangGraph安全路由和工具调度
├─ reflective_agent.py     # 执行反馈与反思重试
├─ scratch_path.py         # 中心线、平滑、等弧长采样
├─ calibration.py          # 像素到基座坐标和安全距离
├─ mujoco_robot.py         # UR5e逆解、轨迹、动画和指标
├─ tools.py                # RAG、库存和机器人工具
├─ rag.py                  # FAISS+TF-IDF本地检索
├─ vision.py               # 合成场景和确定性视觉基线
├─ benchmark.py            # 三场景离线评测
├─ manual.txt              # 本地维修手册
├─ assets/robot/ur5e/      # 开源UR5e模型及许可证
├─ docs/                   # 项目报告与演示素材
└─ tests/                  # pytest离线回归测试
```

## Windows CMD快速运行

以下命令都在普通CMD中执行，不要求PowerShell：

```bat
D:
cd /d D:\ChatGPTProjects\industrial_robot_agent
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```

然后用记事本打开`.env`，只在本机填写DeepSeek密钥：

```text
DEEPSEEK_API_KEY=你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_TIMEOUT_SECONDS=60
```

不要把`.env`截图、发送给别人或提交到GitHub。

启动网页：

```bat
python -m streamlit run app.py
```

首次看到Streamlit的Email提示时直接按回车。网页中选择场景或上传图片，再输入：

- `开始检测`：运行正常闭环。
- `开始反思测试`：第一次执行模拟失败，再观察反思重试。
- `为什么机械臂没有移动`：根据上一轮结果进行Agent解释，不重复执行。
- `退出`：停止当前会话，不再调用工具。

命令行模式：

```bat
python main.py
```

## 测试

先运行不依赖DeepSeek的测试，能更快区分本地算法问题和API问题：

```bat
python test_scratch_path.py
python test_continuous_scan.py
python test_pipeline.py
python benchmark.py
```

完整网页冒烟测试：

```bat
python -m streamlit run app.py
```

如果运行失败，先查看控制台信息和`logs/app.log`，再按感知、路径、标定、机械臂的顺序逐层定位。

仓库配置了GitHub Actions。每次推送和拉取请求都会在不使用API密钥的情况下运行编译检查与核心离线回归测试。

## 模型来源与项目归属

机械臂模型来自[Google DeepMind MuJoCo Menagerie的Universal Robots UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e)，原模型与资源按照BSD-3-Clause许可证使用，许可证保留在`assets/robot/ur5e/LICENSE`。

本项目自行完成的部分包括：VLM结构化提示与校验、Agent复核、LangGraph编排、RAG维修检索、安全门控、反思重试、二维路径提取、模拟标定、UR5e连续复检控制、执行指标、Streamlit界面和测试代码。

## 许可说明

本项目原创代码用于公开展示，版权归作者所有，未授权复制、修改或再发布。UR5e模型及其资源继续遵循`assets/robot/ur5e/LICENSE`中的BSD-3-Clause许可证。

## 项目边界

1. 没有真实相机、深度传感器或机械臂，固定深度和手眼外参均为模拟值。
2. VLM在少量图片上的演示结果不等于经过工业数据集验证的检测精度。
3. 合成图片用于确定性回归，不代表复杂光照、纹理和油污条件。
4. 未实现真实碰撞环境、动力学控制器和PLC/MES通信。
5. 当前没有引入自训练深度学习模型，因为缺少可靠标注数据；项目不虚构训练精度。

## 后续提升顺序

后续工作按数据可信度和工程风险排序：

1. 用标定板完成真实相机内参和手眼标定，报告重投影误差与空间定位误差。
2. 收集同一工件、不同光照下的无缺陷/一般/严重图片，先做盲测集和混淆矩阵。
3. 加入结构光或激光轮廓传感器，形成真实深度复检和二维/三维结果融合。
4. 在MuJoCo中增加工装、碰撞体和扫描速度约束，再接ROS 2/MoveIt做控制接口。
5. 把每次Agent决策、工具输入输出和人工确认写入可回放的审计记录。

当前版本已经形成可复现的软件闭环，下一阶段重点是补充真实标定、盲测数据和传感器测量结果。

## 项目报告

- [查看完整项目报告](docs/FINAL_PROJECT_REPORT.md)

项目作者：金洪旭  
当前版本：2026-12-02
