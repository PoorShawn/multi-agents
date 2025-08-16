import datetime
import os
import cv2
import json
import logging
import argparse
import tempfile
import dashscope
from dotenv import load_dotenv
from dashscope import MultiModalConversation
from autogen import AssistantAgent, UserProxyAgent

# Set up logging
logging.basicConfig(
    level=logging.DEBUG,  # Set to DEBUG for detailed logs
    format='%(asctime)s - %(name)s - %(levelname)s - %(funcName)s - Line %(lineno)d - %(message)s',
    handlers=[
        logging.FileHandler("application.log", encoding="utf-8"),
        logging.StreamHandler()  # Logs to console as well
    ]
)
logger = logging.getLogger(__name__)

# Load api key from environment variable
load_dotenv('.env')
dash_scope_api_key = os.getenv('DASH_SCOPE_API_KEY')
deep_seek_api_key = os.getenv('DEEP_SEEK_API_KEY')

# Load config and parse args
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--metadata_path',
        type=str,
        default='data/data.json',
        help='path to metadata file with labels'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/results',
        help='directory to save results'
    )
    parser.add_argument(
        '--sample_limit',
        type=int,
        default=50,
        help='number of samples to process'
    )

    return parser.parse_args()

# Initialize agents
def analyze_text_sentiment(text_content):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant who is good at sentiment analysis.",
        },
        {
            "role": "user",
            "content": f"Please analyse the sentiment(positive, neutral or negative) of this text: '{text_content}'.",
        },
    ]

    response = dashscope.Generation.call(
        api_key = dash_scope_api_key,
        model="qwen-plus",
        messages=messages,
        result_format="message"
    )
    return response

def analyze_audio_sentiment(audio_file_path):
    dashscope.api_key = dash_scope_api_key

    messages = [
        {
            "role": "system",
            "content": [{"text": "You are a helpful assistant who is good at sentiment analysis."}],
        },
        {
            "role": "user",
            "content": [{"audio": audio_file_path}, {"text": "Please analyse the content and sentiment(positive, neutral or negative) of this audio."}],
        },
    ]

    response = MultiModalConversation.call(model="qwen-audio-turbo-latest", messages=messages)
    return response

def extract_video_frames(video_file_path, num_frames):
    cap = cv2.VideoCapture(video_file_path)
    if not cap.isOpened():
        logger.error(f"Error opening video file {video_file_path}")
        return [], None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    if total_frames <= num_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]

    temp_dir = tempfile.mkdtemp()
    frame_paths = []

    try:
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:  
                frame_path = os.path.join(temp_dir, f"{i:03d}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
            else:
                print(f"Error reading frame {frame_idx} from {video_file_path}")
    finally:
        cap.release()
        
    return frame_paths, temp_dir  # 返回临时目录路径以便后续清理

def analyze_video_sentiment(video_file_path):
    dashscope.api_key = dash_scope_api_key

    frame_paths, temp_dir = extract_video_frames(video_file_path, 10)
    try:
        messages = [
            {
                "role": "system",
                "content": [{"text": "You are a helpful assistant."}],
            },
            {
                "role": "user",
                "content": [
                    {"video": frame_paths}, 
                    {"text": "Please analyse the content and emotion(positive, neutral or negative) in this video."}
                ],
            },
        ]

        response = MultiModalConversation.call(model="qwen-vl-max-latest", messages=messages)
        return response
    finally:
        # 清理临时文件
        if os.path.exists(temp_dir):
            for file in frame_paths:
                try:
                    os.remove(file)
                except:
                    pass
            try:
                os.rmdir(temp_dir)
            except:
                pass

def create_agents():
    coordinator = AssistantAgent(
        name='Coordinator',
        system_message='You are good at sentiment analysis',
        llm_config={
            'config_list': [{
                'model': 'deepseek-chat',
                'api_key': deep_seek_api_key,
                'base_url': 'https://api.deepseek.com'
            }]
        }
    )

    user_proxy = UserProxyAgent(
        name='user',
        human_input_mode='NEVER',
        max_consecutive_auto_reply=10
    )

    return coordinator, user_proxy

def extract_sentiment_result(response):
    """
    Extracts sentiment and content from the API response.

    Args:
        response (str or object): The JSON response from the API, either as a string or an object.

    Returns:
        dict: A dictionary containing 'content' and 'emotion' if available.
    """
    try:
        # If the response is not a string, convert it to a JSON string
        if not isinstance(response, str):
            response = json.dumps(response)

        # Parse the JSON response
        data = json.loads(response)

        # Ensure the status code is 200
        if data.get("status_code") != 200:
            return {"error": "Invalid status code", "content": None, "emotion": None}

        # Navigate to the choices array
        choices = data.get("output", {}).get("choices", [])
        if not choices:
            return {"error": "No choices found", "content": None, "emotion": None}

        # Extract the content and emotion
        message = choices[0].get("message", {}).get("content", None)
        if not message:
            return {"error": "No message content found", "content": None, "emotion": None}

        # Parse the content for emotion and text
        content = message[0].get("text", None) if isinstance(message, list) else message
        emotion = "negative" if "negative" in content.lower() else "neutral"  # Simplified emotion extraction

        return {"content": content, "emotion": emotion}

    except json.JSONDecodeError:
        return {"error": "Invalid JSON response", "content": None, "emotion": None}
    except Exception as e:
        return {"error": str(e), "content": None, "emotion": None}
    
def main():
    args = parse_args()

    # 创建输出目录
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    # 加载或初始化结果日志文件
    result_log_file = os.path.join(args.output_dir, 'result_log.json')
    result_log = []

    if os.path.exists(result_log_file) and os.path.getsize(result_log_file) > 0:
        with open(result_log_file, 'r', encoding='utf-8') as f:
            try:
                result_log = json.load(f)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to decode JSON from {result_log_file}: {e}")
                result_log = {}  # 使用默认值或处理逻辑
    else:
        logger.warning(f"{result_log_file} is missing or empty. Initializing with an empty result log.")
        result_log = {}  # 使用默认值
    
    # 统一的文件加载逻辑
    if os.path.exists(result_log_file):
        try:
            with open(result_log_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content:
                    result_log = json.loads(content)
                else:
                    logger.warning(f"Result log file {result_log_file} is empty. Initializing as an empty list.")
            logger.info(f"Loaded existing result log from {result_log_file}")
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Error loading existing result log: {e}", exc_info=True)
    else:
        logger.info("Created new result log")

    # 定义统一的保存函数
    def save_result_log(result_log, result_log_file):
        temp_file = f"{result_log_file}.tmp"
        try:
            with open(temp_file, 'w', encoding='utf-8') as tf:
                json.dump(result_log, tf, ensure_ascii=False, indent=2)
            os.replace(temp_file, result_log_file)  # 原子性替换
            logger.info(f"Results saved successfully to {result_log_file}")
        except Exception as e:
            logger.error(f"Failed to save results to {result_log_file}: {e}", exc_info=True)
            if os.path.exists(temp_file):
                os.remove(temp_file)

    # 加载元数据
    try:
        with open(args.metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        logger.info(f"Loaded metadata from {args.metadata_path}")
    except Exception as e:
        logger.error(f"Failed to load metadata from {args.metadata_path}: {e}", exc_info=True)
        return

    # 创建代理
    try:
        coordinator, user_proxy = create_agents()
        logger.info("Agents created successfully")
    except Exception as e:
        logger.error("Failed to create agents", exc_info=True)
        return

    # 加载或初始化结果日志文件
    result_log_file = os.path.join(args.output_dir, 'result_log.json')
    if os.path.exists(result_log_file):
        try:
            with open(result_log_file, 'r', encoding='utf-8') as f:
                result_log = json.load(f)
            logger.info(f"Loaded existing result log from {result_log_file}")
        except Exception as e:
            logger.error(f"Error loading existing result log: {e}", exc_info=True)
            result_log = []
    else:
        result_log = []
        logger.info("Created new result log")
    
    # 初始化计数器和已处理样本集合
    sample_count = 0
    processed_samples = {(item['video_id'], item['clip_id']) for item in result_log}
    
    for sample in metadata:
        if sample_count >= args.sample_limit:
            logger.info(f"Reached sample limit: {args.sample_limit}")
            break

        video_id = sample['video_id']
        clip_id = sample['clip_id']
        
        # 检查是否已处理过该样本
        if (video_id, clip_id) in processed_samples:
            logger.info(f"Skipping already processed sample: video_id={video_id}, clip_id={clip_id}")
            continue
            
        logger.info(f"Processing sample: video_id={video_id}, clip_id={clip_id}")
        
        text_content = sample['text']
        audio_path = os.path.join('data', 'audio', str(video_id), f"{clip_id}.wav")
        video_path = os.path.join('data', 'video', str(video_id), f"{clip_id}.mp4")

        if not all(os.path.exists(p) for p in [audio_path, video_path]):
            logger.warning(f"Missing files for sample: video_id={video_id}, clip_id={clip_id}")
            continue

        try:
            logger.debug(f"Analyzing text sentiment for video_id={video_id}, clip_id={clip_id}")
            text_result = analyze_text_sentiment(text_content)
            text_sentiment = extract_sentiment_result(text_result)

            logger.debug(f"Analyzing audio sentiment for video_id={video_id}, clip_id={clip_id}")
            audio_result = analyze_audio_sentiment(audio_path)
            audio_sentiment = extract_sentiment_result(audio_result)

            logger.debug(f"Analyzing video sentiment for video_id={video_id}, clip_id={clip_id}")
            video_result = analyze_video_sentiment(video_path)
            video_sentiment = extract_sentiment_result(video_result)

            message = f'''
                - Result of sentiment analysis of text: {text_sentiment}
                - Result of sentiment analysis of audio: {audio_sentiment}
                - Result of sentiment analysis of video: {video_sentiment}
                Please combine the three above results and give me the final sentiment analysis (positive, neutral or negative).
            '''
            logger.debug(f"Initiating chat with coordinator for video_id={video_id}, clip_id={clip_id}")
            chat_result = user_proxy.initiate_chat(coordinator, message=message)

            # 确保 chat_result 可序列化
            try:
                chat_result_serializable = json.loads(json.dumps(chat_result, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o)))
            except TypeError as e:
                logger.error(f"Chat result is not serializable: {e}")
                chat_result_serializable = str(chat_result)

            final_sentiment = extract_sentiment_result(chat_result_serializable)

            # 创建当前样本的结果记录
            current_result = {
                'video_id': video_id,
                'clip_id': clip_id,
                'analysis_results': {
                    'text': {
                        'raw_response': text_result,
                        'sentiment': text_sentiment
                    },
                    'audio': {
                        'raw_response': audio_result,
                        'sentiment': audio_sentiment
                    },
                    'video': {
                        'raw_response': video_result,
                        'sentiment': video_sentiment
                    }
                },
                'final_sentiment': {
                    'raw_response': chat_result_serializable,
                    'sentiment': final_sentiment
                },
                'timestamp': datetime.datetime.now().isoformat()
            }

            # 添加到结果日志
            result_log.append(current_result)
            
            # 每处理完一个样本就保存
            save_result_log(result_log, result_log_file)

            sample_count += 1

        except Exception as e:
            logger.error(f"Error processing sample: video_id={video_id}, clip_id={clip_id}: {e}", exc_info=True)
            continue

    # 确保最后的结果被保存（这里保留是为了以防万一）
    save_result_log(force=True)

    try:
        with open(result_log_file, 'w', encoding='utf-8') as rf:
            json.dump(result_log, rf, ensure_ascii=False, indent=2)
        logger.info("Final results saved successfully")
    except Exception as save_error:
        logger.error(f"Error saving final results: {save_error}", exc_info=True)

    logger.info("The sentiment analysis of multi-agents has been finished!")

if __name__ == '__main__':
    main()
