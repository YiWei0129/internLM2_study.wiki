1 完成SSH连接
SSH全称Secure Shell，中文翻译为安全外壳，它是一种网络安全协议，通过加密和认证机制实现安全的访问和文件传输等业务。SSH 协议通过对网络数据进行加密和验证，在不安全的网络环境中提供了安全的网络服务。

SSH 是（C/S架构）由服务器和客户端组成，为建立安全的 SSH 通道，双方需要先建立 TCP 连接，然后协商使用的版本号和各类算法，并生成相同的会话密钥用于后续的对称加密。在完成用户认证后，双方即可建立会话进行数据交互。
创建开发机，点击SSH连接

打开本地电脑的power shell
复制登录命令和密码，回车，完成SSH连接

hostname查看开发机名称
uname -a查看开发机内核信息
lsb_release -a查看开发机版本信息
nvidia-smi查看GPU的信息
![image](https://github.com/user-attachments/assets/338d7187-cbb1-4a4e-8591-88e3f0eb6879)


2. 端口映射
端口映射是一种网络技术，它可以将外网中的任意端口映射到内网中的相应端口，实现内网与外网之间的通信。通过端口映射，可以在外网访问内网中的服务或应用，实现跨越网络的便捷通信。
那么我们使用开发机为什么要进行端口映射呢？
因为在后续的课程中我们会进行模型web_demo的部署实践，那在这个过程中，很有可能遇到web ui加载不全的问题。这是因为开发机Web IDE中运行web_demo时，直接访问开发机内 http/https 服务可能会遇到代理问题，外网链接的ui资源没有被加载完全。

开发机-自定义服务-复制第二条命令
![image](https://github.com/user-attachments/assets/e121b0fd-d4e4-4afa-9c03-4a60f590f629)

进入开发机，在WED IDE上新建hello_world.py, 复制教程代码
在终端中安装依赖：pip install gradio==4.29.0
![image](https://github.com/user-attachments/assets/26b76e6d-5faf-42fd-87c0-362e17c776a3)

运行hello_world.py: python hello_world.py
![image](https://github.com/user-attachments/assets/f32e4e6f-d69f-4353-a740-ff82805f6a66)


在power shell上面输入命令和代码，重新点击链接
![image](https://github.com/user-attachments/assets/f40840b9-9156-4307-bf4d-a1cfed464133)
![image](https://github.com/user-attachments/assets/53b1f704-0344-476f-8467-eb2551a6c6b2)




