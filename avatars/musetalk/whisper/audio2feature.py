import os
#from .whisper import load_model
import soundfile as sf
import numpy as np
import time
import sys
from transformers import AutoFeatureExtractor
from transformers import WhisperModel
import torch
from utils.device import get_device

class Audio2Feature():
    def __init__(self,
                 whisper_model_type="tiny",
                 model_path="./models/whisper",
                 final_norm=True):
        """final_norm: MuseTalk V1.5 train với đầu ra tầng cuối đã qua LayerNorm, V1.0 train với đầu ra chưa chuẩn hóa."""
        self.device = torch.device(get_device())
        self.weight_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.final_norm = bool(final_norm)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
        # Chỉ cần encoder; bỏ decoder để nhẹ VRAM
        self.encoder = WhisperModel.from_pretrained(model_path).encoder
        self.encoder = self.encoder.to(device=self.device, dtype=self.weight_dtype).eval()
        self.encoder.requires_grad_(False)

    def get_sliced_feature(self,
                           feature_array, 
                           vid_idx, 
                           audio_feat_length=[2,2],
                           fps=25):
        """
        Get sliced features based on a given index
        :param feature_array: 
        :param start_idx: the start index of the feature
        :param audio_feat_length:
        :return: 
        """
        length = len(feature_array)
        selected_feature = []
        selected_idx = []

        # Căn đúng tâm cửa sổ Whisper 50Hz quanh vid_idx với padding trái/phải chuẩn MuseTalk
        pad_left = int(audio_feat_length[0])
        pad_right = int(audio_feat_length[1])
        center_idx = int(round(vid_idx * 50.0 / float(fps)))
        left_idx = center_idx - pad_left * 2
        right_idx = center_idx + (pad_right + 1) * 2

        for idx in range(left_idx, right_idx):
            idx = max(0, idx)
            idx = min(length - 1, idx)
            x = feature_array[idx]
            selected_feature.append(x)
            selected_idx.append(idx)

        selected_feature = np.concatenate(selected_feature, axis=0)
        selected_feature = selected_feature.reshape(-1, 384)  # 50*384
        return selected_feature, selected_idx

    def get_sliced_feature_sparse(self,feature_array, vid_idx, audio_feat_length= [2,2],fps = 25):
        """
        Get sliced features based on a given index
        :param feature_array: 
        :param start_idx: the start index of the feature
        :param audio_feat_length:
        :return: 
        """
        length = len(feature_array)
        selected_feature = []
        selected_idx = []

        for dt in range(-audio_feat_length[0],audio_feat_length[1]+1):
            left_idx = int((vid_idx+dt)*50/fps)
            if left_idx<1 or left_idx>length-1:
                print('test-----,left_idx=',left_idx)
                left_idx = max(0, left_idx)
                left_idx = min(length-1, left_idx)

                x = feature_array[left_idx]
                x = x[np.newaxis,:,:]
                x = np.repeat(x, 2, axis=0)
                selected_feature.append(x)
                selected_idx.append(left_idx)
                selected_idx.append(left_idx)
            else:
                x = feature_array[left_idx-1:left_idx+1]
                selected_feature.append(x)
                selected_idx.append(left_idx-1)
                selected_idx.append(left_idx)
        selected_feature = np.concatenate(selected_feature, axis=0)
        selected_feature = selected_feature.reshape(-1, 384)# 50*384
        return selected_feature,selected_idx
    

    def feature2chunks(self,feature_array,fps,batch_size,audio_feat_length = [2,2],start=0):
        whisper_chunks = []
        whisper_idx_multiplier = 50./fps 
        i = 0
        #print(f"video in {fps} FPS, audio idx in 50FPS")
        for _ in range(batch_size):
            # start_idx = int(i * whisper_idx_multiplier)
            # if start_idx>=len(feature_array):
            #     break
            selected_feature,selected_idx = self.get_sliced_feature(feature_array= feature_array,vid_idx = i+start,audio_feat_length=audio_feat_length,fps=fps)
            #print(f"i:{i},selected_idx {selected_idx}")
            whisper_chunks.append(selected_feature)
            i += 1
        return whisper_chunks
    
    @torch.no_grad()
    def _encode(self, wav_data):
        """wav_data: 16kHz mono float32, tối đa 30 giây -> [1500, 5, 384] (50 bước/giây)."""
        input_feature = self.feature_extractor(
            np.asarray(wav_data, dtype=np.float32),
            return_tensors="pt",
            sampling_rate=16000
        ).input_features
        input_feature = input_feature.to(self.device, self.weight_dtype)
        layers = []
        hooks = [self.encoder.layers[0].register_forward_pre_hook(lambda m, a, k: layers.append(a[0] if a else k["hidden_states"]), with_kwargs=True)]
        hooks += [layer.register_forward_hook(lambda m, a, out: layers.append(out[0] if isinstance(out, tuple) else out)) for layer in self.encoder.layers]
        try:
            last = self.encoder(input_feature).last_hidden_state
        finally:
            for h in hooks:
                h.remove()
        if self.final_norm:
            layers[-1] = last
        return torch.stack(layers, dim=2).squeeze(0).float().cpu().numpy()

    def audio2feat(self, wav_data):
        """Đặc trưng của cả đoạn âm thanh. Whisper chỉ nhận 30 giây mỗi lần nên đoạn dài được chia khúc."""
        clip = 30 * 16000
        wav_data = np.asarray(wav_data, dtype=np.float32).reshape(-1)
        if wav_data.size <= clip:
            return self._encode(wav_data)
        return np.concatenate([self._encode(wav_data[i:i + clip]) for i in range(0, wav_data.size, clip)], axis=0)

    # def audio2feat(self,audio_path):
    #     # get the sample rate of the audio
    #     result = self.model.transcribe(audio_path)
    #     embed_list = []
    #     for emb in result['segments']:
    #         encoder_embeddings = emb['encoder_embeddings']
    #         encoder_embeddings = encoder_embeddings.transpose(0,2,1,3)
    #         encoder_embeddings = encoder_embeddings.squeeze(0)
    #         start_idx = int(emb['start'])
    #         end_idx = int(emb['end'])
    #         emb_end_idx = int((end_idx - start_idx)/2)
    #         embed_list.append(encoder_embeddings[:emb_end_idx])
    #     concatenated_array = np.concatenate(embed_list, axis=0)
    #     return concatenated_array

if __name__ == "__main__":
    audio_processor = Audio2Feature(model_path="../../models/whisper/whisper_tiny.pt")
    audio_path = "./test.mp3"
    array = audio_processor.audio2feat(audio_path)
    print(array.shape)
    fps = 25
    whisper_idx_multiplier = 50./fps 

    i = 0
    print(f"video in {fps} FPS, audio idx in 50FPS")
    while 1:
        start_idx = int(i * whisper_idx_multiplier)
        selected_feature,selected_idx = audio_processor.get_sliced_feature(feature_array= array,vid_idx = i,audio_feat_length=[2,2],fps=fps)
        print(f"video idx {i},\t audio idx {selected_idx},\t shape {selected_feature.shape}")
        i += 1
        if start_idx>len(array):
            break
