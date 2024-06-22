# 一、在InternStudio中演示
1.创建开发机
     环境：Cuda11.7-conda
进入开发机；
进入开发机后，在 terminal 中输入环境配置命令 (配置环境时间较长，需耐心等待)：
studio-conda -o internlm-base -t demo
配置完成后，进入到新创建的 
配置完成后，进入到新创建的conda环境之中：
conda activate demo
输入以下命令，完成环境包的安装：
pip install huggingface-hub==0.17.3
pip install transformers==4.34 
pip install psutil==5.9.8
pip install accelerate==0.24.1
pip install streamlit==1.32.2 
pip install matplotlib==3.8.3 
pip install modelscope==1.9.5
pip install sentencepiece==0.1.99

2下载 InternLM2-Chat-1.8B 模型
按路径创建文件夹，并进入到对应文件目录中：
mkdir -p /root/demo
touch /root/demo/cli_demo.py
touch /root/demo/download_mini.py
cd /root/demo
通过左侧文件夹栏目，双击进入 demo 文件夹。
执行命令，下载模型参数文件：
python /root/demo/download_mini.py

3下载运行 Chat-八戒 Demo
在 Web IDE 中执行 bajie_download.py：
python /root/Tutorial/helloworld/bajie_download.py
待程序下载完成后，输入运行命令：
streamlit run /root/Tutorial/helloworld/bajie_chat.py --server.address 127.0.0.1 --server.port 6006
待程序运行的同时，对端口环境配置本地 PowerShell 。使用快捷键组合 Windows + R（Windows 即开始菜单键）打开指令界面，并输入命令，按下回车键。（Mac 用户打开终端即可）
查看开发机端口：

输入密码
链接上之后显示的界面如下：

点入URL：
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/dc08ec9a-ff96-415b-98b5-7375a789b3e3)

可以登录bajie：

![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/b22ac73f-28b0-466c-abd6-01fa58a66200)
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/9208478f-6322-48a8-94cf-fe4be53d7cf4)









# 二、基础作业 (结营必做)
- 使用 InternLM2-Chat-1.8B 模型生成 300 字的小故事（需截图）
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/8db3fa70-66ae-4258-9f1e-9d6bfdaa25ea)


- 使用[书生·浦语 Web](https://internlm-chat.intern-ai.org.cn/) 和浦语对话，和书生·浦语对话，并找到书生·浦语 1 处表现不佳的案例(比如指令遵循表现不佳的案例)，提交到[问卷](https://aicarrier.feishu.cn/share/base/form/shrcn9l8Di10nz4xmheh3LLJfJd)
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/621bbb2c-ed1b-45f4-b634-9fc76aa5300c)
![image](https://github.com/YiWei0129/internLM2_study/assets/59873277/3a70a1e4-83b0-40c4-a3ab-99575c6d75e6)



InternLM给出的方案中，特斯拉model 3不是国产车，是不符合问题的回答。