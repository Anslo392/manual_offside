# offside check  
tiny python script to help eyeball whether the attacker was offside or not

DISCLAIMER: It can mess up if you don't click the points accurately. choose points from a top down list of FIFA defined coordinates or use a reference image  
Use the right pts for each image for optimal accuracy

Retry if the thing looks horribly wrong, its likely the wrong side was interpreted as attack or defense by you

### what it does/how to use
- pick 4 points on the tv frame  
- (optional) pick the same 4 on a pitch diagram you upload, or just use fifa coords from a list
- warps everything into bird’s-eye view  
- drag the offside line left/right  
- line shows up on both views in real time

### to start it

```bash
pip install opencv-python numpy

# with a pitch diagram you insert
python offside_check.py frame.jpg --ref pitch.png

# or just the fifa landmarks from the list
python offside_check.py frame.jpg

``` 

controls while running

R → restart point picking
Space → lock/unlock the offside line 
S → save both views + line projection
Q or Esc → quit 

There's a line thickness slider on the un-transformed image

