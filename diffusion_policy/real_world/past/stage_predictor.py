# 在文件开头添加路径设置
import sys
sys.path.append('/home/hy/Desktop/dp_0314')  # 关键路径设置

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
        
        # ====== 修复：在 __init__ 中创建缓冲区 ======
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
        
        # 进程控制变量
        self.ready_event = mp.Event()
        self.stop_event = mp.Event()
        self.input_lock = mp.Lock()
        self.output_lock = mp.Lock()
        
        # 预测器实例将在run方法中创建
        self.predictor = None
        
    def run(self):
        # 添加项目根目录到系统路径
        import sys
        project_root = "/home/hy/Desktop/dp_0314"  # 确保这是正确的项目路径
        if project_root not in sys.path:
            sys.path.append(project_root)
        
        # 现在导入EnhancedStagePredictor
        from diffusion_policy.real_world.stage_predictor import EnhancedStagePredictor
        
        print(f"[StagePredictorWorker] 开始运行")
        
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
            print("[StagePredictorWorker] ✅ 模型加载成功")
        except Exception as e:
            print(f"[StagePredictorWorker] ❌ 模型加载失败: {str(e)}", exc_info=True)
            self.ready_event.set()
            return
        
        self.ready_event.set()
        print("[StagePredictorWorker] ✅ 准备就绪")
        
        # 2. 主处理循环
        print(f"[StagePredictorWorker] Starting main loop")
        while not self.stop_event.is_set():
            # 尝试获取新图像
            try:
                print("[StagePredictorWorker] 🔄 等待输入...")
                input_data = self.input_buffer.get(out=None)
                print("[StagePredictorWorker] 📬 收到输入数据")

                image = input_data['image']
                print(f"[StagePredictorWorker] 图像形状: {image.shape}, 类型: {image.dtype}")

                # 保存接收到的图像
                cv2.imwrite("worker_received_image.jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                
                # 处理图像并获取预测结果
                current_stage, current_progress, _ = self.predictor.process_frame(image)
                
                # 更新预测结果
                output_data = {
                    'stage': np.int32(current_stage),
                    'progress': current_progress.astype(np.float32),
                    'timestamp': np.float64(time.time())
                }
                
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
