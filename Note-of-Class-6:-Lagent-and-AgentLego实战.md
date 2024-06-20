# 一、Agent学习
## （1）Agent
大模型局限性：幻觉；时效性；可靠性：
智能体的组成：大脑-控制；感知-外部环境感知；动作-响应
智能体范式：
    1)Auto GPT: 选择工具，人工干预，执行工具
    2)Rewoo： 用户输入拆分；分别选择工具解决
    3)ReAct顺序的使用工具

## （2）Lagent
轻量级的开源agent框架
AgentLego：多模态工具包
两者的关系：Legent调用的工具从AgentLego中进行寻找

# 二、Lagent实战
## （1）创建开发机
创建开发机界面选择镜像为 Cuda12.2-conda，并选择 GPU 为30% A100
## （2）配置 conda 环境
mkdir -p /root/agent
studio-conda -t agent -o pytorch-2.1.2
## （3）安装 Lagent 和 AgentLego
为了方便使用 Lagent 的 Web Demo 以及 AgentLego 的 WebUI，选择直接从源码进行安装。
Terminal:
[
cd /root/agent
conda activate agent
git clone https://gitee.com/internlm/lagent.git
cd lagent && git checkout 581d9fb && pip install -e . && cd ..
git clone https://gitee.com/internlm/agentlego.git
cd agentlego && git checkout 7769e0d && pip install -e . && cd ..
]
## (4) 安装其他依赖
terminal:
[conda activate agent
pip install lmdeploy==0.3.0]

## (5) 准备tutorial
cd /root/agent
git clone -b camp2 https://gitee.com/internlm/Tutorial.git
## (6) Lagent Web Demo
Lagent 的 Web Demo 需要用到 LMDeploy 所启动的 api_server，因此我们首先按照下图指示在 vscode terminal 中执行如下代码使用 LMDeploy 启动一个 api_server。

conda activate agent
lmdeploy serve api_server /root/share/new_models/Shanghai_AI_Laboratory/internlm2-chat-7b \
                            --server-name 127.0.0.1 \
                            --model-name internlm2-chat-7b \
                            --cache-max-entry-count 0.1
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/3e437dc3-f7d5-420f-95ec-ea76e2fca35e)



新建一个 terminal 以启动 Lagent Web Demo。在新建的 terminal 中执行如下指令：
terminal：
conda activate agent
cd /root/agent/lagent/examples
streamlit run internlm2_agent_web_demo.py --server.address 127.0.0.1 --server.port 7860

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/850d8b6e-494f-4790-b05d-2e50b41918da)

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/2bc7079c-404f-4519-be98-dd848316bcee)


点击链接：
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/d56e6237-b895-4571-9bb1-34c0e23d5e53)


选择：首先输入模型 IP 为 127.0.0.1:23333，在输入完成后按下回车键以确认。并选择插件为 ArxivSearch，以让模型获得在 arxiv 上搜索论文的能力。
我们输入“请帮我搜索 InternLM2 Technical Report” 以让模型搜索书生·浦语2的技术报告。效果如下图所示，可以看到模型正确输出了 InternLM2 技术报告的相关信息。

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/3c9edd7d-0617-44a6-97aa-029ba3f25a4f)

## （7）AgentLego使用

### 1)  直接使用 AgentLego
terminal: 
cd /root/agent
wget http://download.openmmlab.com/agentlego/road.jpg

安装工具
AgentLego 所实现的目标检测工具是基于 mmdet (MMDetection) 算法库中的 RTMDet-Large 模型，因此我们首先安装 mim，然后通过 mim 工具来安装 mmdet。

新建文件
touch /root/agent/direct_use.py

在该文件粘贴：
import re

import cv2
from agentlego.apis import load_tool

tool = load_tool('ObjectDetection', device='cuda')

visualization = tool('/root/agent/road.jpg')
print(visualization)

image = cv2.imread('/root/agent/road.jpg')

preds = visualization.split('\n')
pattern = r'(\w+) \((\d+), (\d+), (\d+), (\d+)\), score (\d+)'

for pred in preds:
    name, x1, y1, x2, y2, score = re.match(pattern, pred).groups()
    x1, y1, x2, y2, score = int(x1), int(y1), int(x2), int(y2), int(score)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 1)
    cv2.putText(image, f'{name} {score}', (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1)

cv2.imwrite('/root/agent/road_detection_direct.jpg', image)

执行程序
python /root/agent/direct_use.py

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/c802570d-5fc9-4446-8a4b-5ca7ef31ce89)

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/7546633b-cec4-409b-a844-b5e32e5065eb)

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/154de477-0525-46c0-8489-ecc7c9ca1c01)



### 2) 作为智能体工具使用
修改相关文件；
由于 AgentLego 算法库默认使用 InternLM2-Chat-20B 模型，因此我们首先需要修改 /root/agent/agentlego/webui/modules/agents/lagent_agent.py 文件的第 105行位置，将 internlm2-chat-20b 修改为 internlm2-chat-7b，即

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/76c6e22e-f7ad-43e0-9ed9-26973931ec40)

使用 LMDeploy 部署
在 vscode terminal 中执行如下代码使用 LMDeploy 启动一个 api_server。
conda activate agent
lmdeploy serve api_server /root/share/new_models/Shanghai_AI_Laboratory/internlm2-chat-7b \
                            --server-name 127.0.0.1 \
                            --model-name internlm2-chat-7b \
                            --cache-max-entry-count 0.1
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/d5085f34-6968-4246-9383-db44fcd73df8)


启动 AgentLego WebUI
新建terminal
conda activate agent
cd /root/agent/agentlego/webui
python one_click.py


在等待 LMDeploy 的 api_server 与 AgentLego WebUI 完全启动后（如下图所示），在本地进行端口映射，将 LMDeploy api_server 的23333端口以及 AgentLego WebUI 的7860端口映射到本地。可以执行：
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/77bc7db3-b751-4f3a-aa19-7cf177f0df61)


点击上方 Agent 进入 Agent 配置页面。（如①所示）
点击 Agent 下方框，选择 New Agent。（如②所示）
选择 Agent Class 为 lagent.InternLM2Agent。（如③所示）
输入模型 URL 为 http://127.0.0.1:23333/ 。（如④所示）


输入 Agent name，自定义即可，图中输入了 internlm2。（如⑤所示）

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/9a52e2a8-5e48-431e-8f3e-b4311954ec95)

点击 save to 以保存配置，这样在下次使用时只需在第2步时选择 Agent 为 internlm2 后点击 load 以加载就可以了。（如⑥所示）
点击 load 以加载配置。
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/3d6aca5a-20a5-4124-bc9d-c24e393e6f01)

然后配置工具，如下图所示。

点击上方 Tools 页面进入工具配置页面。（如①所示）
点击 Tools 下方框，选择 New Tool 以加载新工具。（如②所示）
选择 Tool Class 为 ObjectDetection。（如③所示）
点击 save 以保存配置。（如④所示）
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/9ce4d82a-ac68-4985-8796-a9d7296b354e)
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/3880e4b8-4acd-4d76-a4cd-0ac5e5c2ef41)
