import multiprocessing as mp
import numpy as np
import time
import os
import cv2
import torch
import imageio
import zarr
from tqdm import tqdm
from protas.test1 import EnhancedStagePredictor
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer

class StagePredictorWorker(mp.Process):
    def __init__(self, config, input_shm_manager, output_shm_manager):
        super().__init__()
        self.config = config
        self.input_shm_manager = input_shm_manager
        self.output_shm_manager = output_shm_manager
        self.stop_event = mp.Event()
        self.ready_event = mp.Event()
        
    def run(self):
        # 1. 初始化预测器
        print(f"[StagePredictorWorker] Initializing predictor with config: {self.config}")
        try:
            self.predictor = EnhancedStagePredictor(
                model_path=self.config['model_path'],
                mapping_file=self.config['mapping_file'],
                graph_path=self.config['graph_path'],
                device=self.config['device'],
                history_size=self.config['history_size'],
                model_type=self.config['model_type']
            )
            print("[StagePredictorWorker] 预测器初始化成功")
        except Exception as e:
            print(f"[StagePredictorWorker] 预测器初始化失败: {str(e)}")
            self.ready_event.set()
            return
        
        # 2. 创建输入输出缓冲区
        # 输入缓冲区: 存储图像数据
        input_examples = {
            'image': np.empty(
                (self.config['height'], self.config['width'], 3), 
                dtype=np.uint8
            )
        }
        self.input_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=self.input_shm_manager,
            examples=input_examples,
            get_max_k=1,
            get_time_budget=0.1,
            put_desired_frequency=self.config['fps']
        )
        
        # 输出缓冲区: 存储预测结果
        output_examples = {
            'stage': np.int32(-1),
            'progress': np.zeros(self.config['max_classes'], dtype=np.float32),
            'timestamp': np.float64(0.0)
        }
        self.output_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=self.output_shm_manager,
            examples=output_examples,
            get_max_k=1,
            get_time_budget=0.1,
            put_desired_frequency=self.config['fps']
        )
        
        print(f"[StagePredictorWorker] Buffers initialized")
        self.ready_event.set()
        
        # 3. 主处理循环
        print(f"[StagePredictorWorker] Starting main loop")
        while not self.stop_event.is_set():
            # 尝试获取新图像
            try:
                input_data = self.input_buffer.get(out=None)
                image = input_data['image']
                
                # 处理图像并获取预测结果
                current_stage, current_progress, _ = self.predictor.process_frame(image)
                
                # 更新预测结果
                output_data = {
                    'stage': np.int32(current_stage),
                    'progress': current_progress.astype(np.float32),
                    'timestamp': np.float64(time.time())
                }
                
                # 写入输出缓冲区
                self.output_buffer.put(output_data)
                
            except Exception as e:
                # 处理异常，避免进程崩溃
                if self.config['verbose']:
                    print(f"[StagePredictorWorker] Error: {str(e)}")
                time.sleep(0.01)
    
    def stop(self):
        self.stop_event.set()
        self.join()
        print(f"[StagePredictorWorker] Stopped")

# 使用示例
if __name__ == "__main__":
    # 配置参数
    config = {
        'model_path': "/home/hy/Desktop/dp_0314/protas/models/0626/data_camera_0_custom_i3d/split_1/epoch-150.model",
        'mapping_file': "./data/data_camera_0_custom_i3d/mapping.txt",
        'graph_path': "./data/data_camera_0_custom_i3d/graph/graph.pkl",
        'width': 640, 
        'height': 480,
        'max_classes': 64,
        'device': "cuda" if torch.cuda.is_available() else "cpu",
        'history_size': 64,
        'model_type': 'custom_i3d',
        'fps': 30,
        'verbose': True
    }
    
    ZARR_PATH = "/home/hy/Desktop/dp_0314/data/place621/replay_buffer.zarr"
    VIDEO_DIR = "/home/hy/Desktop/dp_0314/protas/video"
    IMAGE_KEY = "data/camera_0"
    
    # 检查文件是否存在
    for path in [ZARR_PATH, config['model_path'], config['mapping_file'], config['graph_path']]:
        if not os.path.exists(path):
            print(f"错误: 文件不存在 - {path}")
            exit(1)
    
    # 确保视频目录存在
    os.makedirs(VIDEO_DIR, exist_ok=True)
    
    # 创建共享内存管理器
    shm_manager = SharedMemoryManager()
    shm_manager.start()
    
    # 创建输入和输出的共享内存管理器
    input_shm_manager = SharedMemoryManager()
    input_shm_manager.start()
    
    output_shm_manager = SharedMemoryManager()
    output_shm_manager.start()
    
    # 启动预测器工作进程
    print("启动预测器工作进程...")
    worker = StagePredictorWorker(
        config=config,
        input_shm_manager=input_shm_manager,
        output_shm_manager=output_shm_manager
    )
    worker.start()
    
    # 等待预测器初始化完成
    worker.ready_event.wait()
    print("预测器工作进程已就绪")
    
    # 打开Zarr存储
    zarr_store = zarr.open(ZARR_PATH, mode='r')
    print("Zarr存储成功打开")
    
    # 获取episode信息
    episode_ends = zarr_store['meta/episode_ends'][:]
    episode_starts = np.concatenate([[0], episode_ends[:-1] + 1])
    num_episodes = len(episode_ends)
    print(f"加载了 {num_episodes} 个episodes")
    
    # 设置要处理的episode数量和帧数
    num_episodes_to_process = min(20, num_episodes)  # 只处理前20个episode
    frames_per_episode = 1500  # 每个episode处理1500帧
    
    # 创建可视化窗口
    cv2.namedWindow("Stage Prediction", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Stage Prediction", 1280, 720)
    
    # 遍历选定的episodes
    for ep_idx in range(num_episodes_to_process):
        print(f"\n处理episode {ep_idx+1}/{num_episodes_to_process}")
        
        start_idx = episode_starts[ep_idx]
        end_idx = episode_ends[ep_idx]
        seq_length = end_idx - start_idx + 1
        frames_to_process = min(seq_length, frames_per_episode)
        
        # 获取真实阶段标签
        true_stages = zarr_store['data/stage'][start_idx:start_idx+frames_to_process]
        
        # 从IMAGE_KEY读取图像
        images = zarr_store[IMAGE_KEY][start_idx:start_idx+frames_to_process]
        
        # 创建视频文件名
        image_key_name = IMAGE_KEY.split('/')[-1]
        video_filename = os.path.join(VIDEO_DIR, f"{image_key_name}_episode_{ep_idx}.mp4")
        print(f"视频将保存至: {video_filename}")
        
        # 初始化视频写入器
        frame_height, frame_width = images[0].shape[:2]
        writer = imageio.get_writer(
            video_filename, 
            fps=30, 
            codec='libx264', 
            quality=10,
            pixelformat='yuv420p'
        )
        
        # 进度条
        progress_bar = tqdm(total=frames_to_process, desc=f"Episode {ep_idx}")
        
        # 遍历episode中的每一帧
        for t in range(frames_to_process):
            # 读取图像帧 (BGR格式)
            frame_bgr = images[t]
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            
            try:
                # 将图像发送到预测器
                input_data = {'image': frame_rgb}
                worker.input_buffer.put(input_data)
                
                # 尝试获取预测结果
                prediction = worker.output_buffer.get(out=None)
                current_stage = prediction['stage']
                current_progress = prediction['progress']
                
                # 获取真实阶段
                true_stage_value = int(true_stages[t]) if t < len(true_stages) else None
                
                # 创建可视化
                viz_frame = worker.predictor.create_visualization(frame_rgb, true_stage=true_stage_value)
                
                # 打印预测结果
                stage_name = worker.predictor.get_stage_name(current_stage)
                print(f"帧 {t+1}/{frames_to_process}: 预测阶段 {stage_name}, 进度 {current_progress[current_stage]:.2f}")
                
            except Exception as e:
                print(f"处理失败: {str(e)}")
                viz_frame = frame_rgb.copy()
                cv2.putText(viz_frame, f"Error: {str(e)}", (20, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # 显示图像
            cv2.imshow("Stage Prediction", viz_frame)
            
            # 将帧写入视频文件
            writer.append_data(cv2.cvtColor(viz_frame, cv2.COLOR_BGR2RGB))
            
            # 更新进度条
            progress_bar.update(1)
            
            # 检查按键
            key = cv2.waitKey(1)
            if key == 27:  # ESC键退出
                cv2.destroyAllWindows()
                writer.close()
                worker.stop()
                exit()
            elif key == ord('p'):  # P键暂停
                print("暂停中，按'c'继续...")
                while cv2.waitKey(0) not in [ord('c'), 27]:
                    pass
                if key == 27:
                    cv2.destroyAllWindows()
                    writer.close()
                    worker.stop()
                    exit()
            elif key == ord('s'):  # S键跳过当前episode
                print("跳过当前episode...")
                break
        
        # 关闭当前episode的进度条
        progress_bar.close()
        writer.close()
        print(f"视频已保存至: {video_filename}")
    
    # 清理资源
    cv2.destroyAllWindows()
    worker.stop()
    shm_manager.shutdown()
    input_shm_manager.shutdown()
    output_shm_manager.shutdown()
    print("处理完成！")