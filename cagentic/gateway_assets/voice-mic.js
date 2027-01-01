/* The microphone, on the browser's own thread for sound. It hands on pieces of a tenth of a second,
   16000 samples a second, which is what the speech recognition reads. */
const RATE=16000, PIECE=1536;
class Mic extends AudioWorkletProcessor{
  constructor(){ super(); this.piece=new Float32Array(PIECE); this.have=0; this.sum=0; this.count=0; this.at=0; }
  process([input]){
    const sound=input[0]; if(!sound) return true;
    // Where the browser keeps to the speed of the microphone (mostly 48000), several samples make one.
    const step=sampleRate/RATE;
    for(const sample of sound){
      this.sum+=sample; this.count++; this.at++;
      if(this.at<step) continue;
      this.at-=step; this.piece[this.have++]=this.sum/this.count; this.sum=this.count=0;
      if(this.have<PIECE) continue;
      this.port.postMessage(this.piece,[this.piece.buffer]); this.piece=new Float32Array(PIECE); this.have=0;
    }
    return true;
  }
}
registerProcessor('mic',Mic);
