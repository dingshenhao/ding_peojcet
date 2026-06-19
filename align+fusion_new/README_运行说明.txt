# 修改版脚本说明

这些脚本已按照你当前的解压目录改好，默认读取：

D:\D_project\Data\embedding_true\fusion_raw_encoder_embeddings_20260519_211528\fusion_raw_encoder_embeddings_20260519_211528\text
D:\D_project\Data\embedding_true\fusion_raw_encoder_embeddings_20260519_211528\fusion_raw_encoder_embeddings_20260519_211528\audio

默认输出到：

D:\D_project\Data\embedding_true\fusion_results\对应方法名

每个脚本都可以单独运行，例如：

D:\Anaconda\python.exe D:\D_project\code\align+fusion_new\method_C_direct_concat.py

如果你想临时测试 F/G 神经网络方法，可以降低 epoch：

D:\Anaconda\python.exe D:\D_project\code\align+fusion_new\method_F_cosine_alignment_gated_fusion.py --epochs 30 --device auto

注意：如果你把数据解压到了其他目录，则运行时手动指定：

--text_root "你的text文件夹路径" --audio_root "你的audio文件夹路径" --out_dir "你的输出文件夹路径"
