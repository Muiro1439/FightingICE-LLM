from abc import abstractmethod
import re
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
from llm import LLM

class LocalLLaMA(LLM):
    def __init__(self, model_path: str, device: str = "cuda") -> None:
        super().__init__()
        self.device = device
        logger.info(f"decive:  {device}")
        logger.info(f"Loading model from {model_path}")
        
        try:
            # 配置4-bit量化
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                use_fast=True,
                trust_remote_code=True
            )
            
            # 确保有pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
                
            # 加载模型
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                trust_remote_code=True,
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def create_prompt_messages(self, game_state: str) -> list[dict]:
        """创建对话格式的提示"""
        messages = [
            {
                "role": "system",
                "content": "You are the best and most aggressive player in a 2D fighting video game. You will receive the description of the current game state."
            },
            {
                "role": "user",
                "content": f'''{game_state} Reply with only one move. The format should be: `- <name of the move>` separated by a new line.'''
            }
        ]
        return messages

    def format_messages(self, messages: list[dict]) -> str:
        """将消息列表格式化为字符串"""
        formatted_text = ""
        for message in messages:
            formatted_text += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        formatted_text += "<|im_start|>assistant\n"
        return formatted_text

    def get_actions(self, prompt: str) -> list[str]:
        try:
            # 创建对话格式的提示
            messages = self.create_prompt_messages(prompt)
            formatted_prompt = self.format_messages(messages)
            logger.info(f"Formatted prompt:\n{formatted_prompt}")
            
            # 对输入进行编码
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            )
            
            # 将输入移动到正确的设备
            input_ids = inputs.input_ids.to(self.model.device)
            attention_mask = inputs.attention_mask.to(self.model.device)
            
            # 生成回复
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=128,  # 减小生成长度，因为我们只需要一个动作
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1
                )
            
            # 解码输出
            response_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            logger.info(f"Generated response: {response_text}")
            
            # 从响应中提取动作
            # 只获取assistant回复部分
            response = response_text.split("<|im_start|>assistant\n")[-1].strip()
            matches = re.findall(r"- ([\w ]+)", response)
            moves = ["".join(match) for match in matches]
            if not moves:
                logger.warning("No moves found in response")
                return [""]
            return moves
            
        except Exception as e:
            logger.error(f"Error in get_actions: {str(e)}")
            return [""]