# 一、大模型部署简介
## 1 部署定义
  将训练好的模型部署到服务器或者边缘端
## 2 大模型部署面临的挑战
  1）大模型的计算量巨大

  2）内存开销巨大：加载模型+transformer KV缓存，20B模型需要50G显存；

  3）访存瓶颈：显存带宽小目前计算速度远大于访存的显存带宽，gpu大部分在数据交互上；

  4）同一时间请求动态，同时发生的请求量不确定、请求
## 3 大模型部署方法
  1）模型剪枝：对模型中贡献有限的冗余参数进行剪枝，分为非结构化剪枝和结构化剪枝；

  2）知识蒸馏：直接训练一个小模型模仿大模型；

  3）量化：转化为定点数或整数，训练上用浮点，存储用定点；通过量化可以降低访存量，降低数据传输所需要的时间

# 二、LMDeploy实践

## （1）创建开发机

填写开发机名称；选择镜像Cuda12.2-conda；选择10% A100*1GPU；点击“立即创建”。注意请不要选择Cuda11.7-conda的镜像，新版本的lmdeploy会出现兼容性问题。

## （2）搭建环境

terminal: studio-conda -t lmdeploy -o pytorch-2.1.2
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/1367ca2a-c855-4863-b68b-3f40327988db)


## （3）安装LMDeploy

Terminal：conda activate lmdeploy
          
          pip install lmdeploy[all]==0.3.0


安装成功：
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/b726491c-521a-4fb1-8b46-c62eff262ea0)


## (4) 下载模型

在开发机的共享目录中准备好了常用的预训练模型，可以运行如下命令查看
ls /root/share/new_models/Shanghai_AI_Laboratory/
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/9ef49874-b587-4ece-a84f-5a53cc56fc11)

下载以InternLM2-Chat-1.8B模型
terminal: 
cd ~
ln -s /root/share/new_models/Shanghai_AI_Laboratory/internlm2-chat-1_8b /root/
ls
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/f7b021a8-c52d-4715-849f-3684ba84bf0a)


## (5) 使用Transformer库运行拖鞋

点击左上角的图标，打开VSCode。


在左边栏空白区域单击鼠标右键，点击Open in Intergrated Terminal。

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/27143078-12fa-4627-88f4-1c6025960cf3)



终端输入：touch /root/pipeline_transformer.py
生成新pipeline_transformer.py
在新建的文件中复制入以下内容
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("/root/internlm2-chat-1_8b", trust_remote_code=True)

# Set `torch_dtype=torch.float16` to load model in float16, otherwise it will be loaded as float32 and cause OOM Error.
model = AutoModelForCausalLM.from_pretrained("/root/internlm2-chat-1_8b", torch_dtype=torch.float16, trust_remote_code=True).cuda()
model = model.eval()

inp = "hello"
print("[INPUT]", inp)
response, history = model.chat(tokenizer, inp, history=[])
print("[OUTPUT]", response)

inp = "please provide three suggestions about time management"
print("[INPUT]", inp)
response, history = model.chat(tokenizer, inp, history=history)
print("[OUTPUT]", response)
回到终端吗，运行
conda activate lmdeploy
python /root/pipeline_transformer.py

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/8af6bbcf-9de8-42c8-b7a7-94b90a79098d)


## （6）使用LMdeploy与模型对话

Terminal：
conda activate lmdeploy
lmdeploy chat /root/internlm2-chat-1_8b

输入问题即可与大模型进行对话；
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/309d7503-313c-4bed-8714-82aa32d230c1)

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/563fa39c-bc99-49f0-bfef-2b844de96366)


