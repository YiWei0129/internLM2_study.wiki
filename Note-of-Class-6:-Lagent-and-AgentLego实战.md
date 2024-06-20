# 三、Lagent实战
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



新建一个 terminal 以启动 Lagent Web Demo。在新建的 terminal 中执行如下指令：
terminal：
conda activate agent
cd /root/agent/lagent/examples
streamlit run internlm2_agent_web_demo.py --server.address 127.0.0.1 --server.port 7860




点击链接：


选择：首先输入模型 IP 为 127.0.0.1:23333，在输入完成后按下回车键以确认。并选择插件为 ArxivSearch，以让模型获得在 arxiv 上搜索论文的能力。
我们输入“请帮我搜索 InternLM2 Technical Report” 以让模型搜索书生·浦语2的技术报告。效果如下图所示，可以看到模型正确输出了 InternLM2 技术报告的相关信息。


## （7）AgentLego使用

### 1)  直接使用 AgentLego
terminal: 
cd /root/agent
wget http://download.openmmlab.com/agentlego/road.jpg
### 2) 安装工具
AgentLego 所实现的目标检测工具是基于 mmdet (MMDetection) 算法库中的 RTMDet-Large 模型，因此我们首先安装 mim，然后通过 mim 工具来安装 mmdet。
### 3) 新建文件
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

### 4）执行程序
python /root/agent/direct_use.py






### 5) 作为智能体工具使用
5.1 修改相关文件；
由于 AgentLego 算法库默认使用 InternLM2-Chat-20B 模型，因此我们首先需要修改 /root/agent/agentlego/webui/modules/agents/lagent_agent.py 文件的第 105行位置，将 internlm2-chat-20b 修改为 internlm2-chat-7b，即


5.2 使用 LMDeploy 部署
在 vscode terminal 中执行如下代码使用 LMDeploy 启动一个 api_server。
conda activate agent
lmdeploy serve api_server /root/share/new_models/Shanghai_AI_Laboratory/internlm2-chat-7b \
                            --server-name 127.0.0.1 \
                            --model-name internlm2-chat-7b \
                            --cache-max-entry-count 0.1


5.3 启动 AgentLego WebUI
新建terminal
conda activate agent
cd /root/agent/agentlego/webui
python one_click.py


在等待 LMDeploy 的 api_server 与 AgentLego WebUI 完全启动后（如下图所示），在本地进行端口映射，将 LMDeploy api_server 的23333端口以及 AgentLego WebUI 的7860端口映射到本地。可以执行：

点击上方 Agent 进入 Agent 配置页面。（如①所示）
点击 Agent 下方框，选择 New Agent。（如②所示）
选择 Agent Class 为 lagent.InternLM2Agent。（如③所示）
输入模型 URL 为 http://127.0.0.1:23333/ 。（如④所示）
输入 Agent name，自定义即可，图中输入了 internlm2。（如⑤所示）

点击 save to 以保存配置，这样在下次使用时只需在第2步时选择 Agent 为 internlm2 后点击 load 以加载就可以了。（如⑥所示）
点击 load 以加载配置。

然后配置工具，如下图所示。

点击上方 Tools 页面进入工具配置页面。（如①所示）
点击 Tools 下方框，选择 New Tool 以加载新工具。（如②所示）
选择 Tool Class 为 ObjectDetection。（如③所示）
点击 save 以保存配置。（如④所示）