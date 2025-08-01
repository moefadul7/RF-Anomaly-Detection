### Objectives
- Develop efficient techniques to support Generative AI/ML algorithms for RF defense applications, with a focus on detecting mismatches in data distributions between training and live operations.

- Design methods to correct data mismatches following anomaly detection, ensuring Generative AI-enhanced AI/ML algorithms regain optimal performance.

**Note**: It is important to develop computationally tractable measures that can detect these anomalies in the data and apply corrections and/or identify severely-out-of-training-distribution scenarios to ensure the AI/ML is not derailed by these unmodeled mismatch between training and testing data.

### Methodology
RF data and signals often experience various impairments and anomalies due to the dynamic nature of wireless systems, including wireless channels and RF radio frontends. These can manifest as noise, attenuation, and multipath fading. Such factors can significantly affect RF signals, causing deviations from the training (normal) data distribution. This phenomenon is particularly relevant to AI/ML algorithms trained on digital twins, which are then exposed to test data from live operations. The following block diagram can used to described the the entire preprocessing system including anomaly detection and correction prior to applying AI/ML algorithms for advanced RF application.

The goal of this system is improve the efficiency of these RF application by identifying and removing anomalies as a pre-processing step.


#### Anomaly Detection
This work proposes two distinct anomaly detection systems based on non-score-based generative models.

##### Autoencoder (AE)-based Anomaly Detection
This is a basic and straightforward anomaly detection technique that leverages autoencoders' ability to reconstruct the input signal, thereby learning the probability distribution of the normal/original signal.

The AE is trained on the normal/original dataset with the objective of reconstructing the input signal at the output.

![Training of AE-based Anomaly detection](AE_train_detect.png)

The AE is trained on unlabeled data and the reconstruction error of the training set is tracked and saved.

We can use the reconstruction error “e.g. MSE“ as our anomaly score. The saved reconstruction errors based on the training set can be used as a guide to pick a threshold above which the signal can be considered an anomaly.
![Testing of AE-based Anomaly detection](AE_test.png)

Finally, the trained AE can be used to detect anomaly by flagging the input signal Y for which the reconstruction error (anomaly score) is greater than a threshold.


$$

Threshold = |Y - \hat{Y} |

$$

$$

R_{\text{error}} \ge \text{Threshold}

$$

**Note**: The threshold can be determined based on the statistical analysis of the error that corresponds to the training signal … You can initially try something like the 90% percentile. 
#### GAN-based Anomaly Detection 
Another class of of non-score generative models is GAN. The approach in this section leverages GAN-based architecture to train the generator G such that it learns the distribution of the normal data without anomalies present. It create a mapping function capable of transforming a noise input $Z$ drawn form a gaussian distribution to an output $G(Z)$. The GAN network is adversarially trained so that $G(Z)$ have the same the distribution of data $P\_{d}(x)$. 
!\[Training of GAN-based Anomaly Detection System\](GAN_Detect_Train.png) 
The discriminator model is trained to detect if the input sample is a real one, or is it generated using $G(Z)$ function. 
The system is trained to optimize the following objective function:
$$

\begin{align}

\\underset{G}{\\min} \\ \\underset{D}{\\max}\~V(D, G) &= E\_{x\\sim P\_{\\text{d}}(x)}\\{\\log\[D(x)\]\\} \\nonumber \\\\

&+ E\_{z\\sim P\_{z}(z)}\\{\\log\[1 - D(G(z))\]\\},

\\label{eqn:GAN_LOSS}

\end{align}

$$

Training and Detection can be performed as follows:
- During training, the input to the generator is a latent vector $Z \\sim \\mathcal{N}(0, I). 
- The inputs to the discriminator are:  
  - $G(Z)$: The generator’s output. 
  - X : real data samples. 
  - An encoder $E$ can be used to compress the size of the latent vector at the input of $D$ to reduce computational complexity. 
  
  !\[GAN-based Anomaly Detection System\](GAN_Detect_Test.png) 
- When generator converges, It can be used to detect anomalies by: 
  1. Using the trained $G$ to generate a latent vector $G(Z)$ from the real distributions. 
  2. Apply $E$ to the test signal $Y$ if needed. 
  3. Calculate the anomaly score using the equation below, where $R\_{\\text{error}} = \\|G(Z) - E(Y)\\|$ and $D\_{\\text{error}} = \\|D(G(Z)) - D(E(Y))\\|$,
$$ 
\\text{Anomaly-Score} = R\_{\\text{error}} + D\_{\\text{error}}
 $$

The Anomaly score can be compared to the one saved during the training using the threshold rule rule from the previous section.