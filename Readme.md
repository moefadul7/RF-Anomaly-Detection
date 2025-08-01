# Objectives

- **Efficient Support for Generative AI/ML in RF Defense Applications**: Develop efficient techniques to enhance Generative AI/ML algorithms for RF defense applications, focusing on identifying mismatches in data distributions between training and live operations.

- **Data Mismatch Correction**: Design methods to address data mismatches detected through anomaly detection, ensuring Generative AI-enhanced AI/ML algorithms maintain optimal performance.

- **Key Requirement**: <span style='color:red'> Develop **computationally efficient** measures to **detect anomalies**, **apply corrections**, and **identify severely out-of-distribution** scenarios, preventing the AI/ML system from being disrupted by unmodeled mismatches.

# Methodology

- RF data often encounters impairments and anomalies due to the dynamic nature of wireless systems, including effects such as noise, attenuation, and multipath fading. These factors can cause deviations from the training (normal) data distribution, particularly for AI/ML algorithms trained on digital twins but tested on live operational data.

- <span style='color:blue'> The following block diagram illustrates the preprocessing pipeline, including anomaly detection and correction, prior to deploying AI/ML algorithms for advanced RF applications:</span>

![Preprocessing System](Images/DC_Process.png)

- This study is an attempt to enhance RF application efficiency by identifying and mitigating anomalies as a preprocessing step.

- Historically, generative models have been employed to detect anomalies in image data. There are two main types of generative models to facilitate the solution of the snomaly detection process:

    1. **Score-based generative models**: AKA Diffusion models. These models learn the distribution of data using the score function which can later be used to generate sample from the same distribution. score function represents the gradient of the log probability density of the data distribution and is estimated by following the diffusion process. <span style='color:green'>This class of generative models is not the focus of this study. </span>
    
    2. **Non score-based models "GANs & VAEs"**: These models directly learn the data distribution through likelihood functions without having to estimate the score function. One class of these models is GAN, which uses adversarial training to model a "generator" function that can be used sample data from the same distribution of training data.
    
<br>
- <span style='color:blue'> One major class of GAN-based anomaly detection techniques that is applied for image processing is:  </span>

 - **Reconstrution-Error Based**: They use reconstuction error between the test input and the generator reconstructed output. high reconstruction error is indication that the test input deviates from the normal data distribution. The adversarial system in this case is trained using only normal samples from the original data distribution. Prior works in this class used a bow-tie architecture for the generator with the goal of reconstructing the test input at the output. The focus is to identify if the generator's latent vector is close enough to the latent space of normal data distribution. The discriminator is then used to assign the latent vector from the generator to either real (normal) or fake (anomalous) class. 
 - <span style='color:green'> To improve the computational efficiency of the GAN-based anomaly detection, this study will use only a **decoder-generator** architecture that attempts to reconstructs a normal signal from a latent vector drawn from a normal distribution $Z \sim \mathcal{N}(0, I)$.</span>   


# **GAN-based Anomaly Detection**

**GANs are employed to learn the distribution of normal data, enabling detection of anomalies.**

- **Training Phase:** The generator $G$ maps a noise input $Z \sim \mathcal{N}(0, I)$ to a distribution resembling normal data $P_{d}(x)$, while the discriminator $D$ distinguishes between real and generated samples.
    
    
- **Dataset**: The data used in this study is aquired from [RadarCommDataset](https://github.com/ANDROComputationalSolutions/RadarCommDataset), that is publicly available for signal and modulation classification. The dataset is maintained by MR Lab and represents a multitask labelled datasets for machine learning and RF wireless applications. It contains radar and communication waveforms that are: 

    1. Synthetically generated
    2. Exposed to dynamic channel effects including noise and multipath
    3. captured over the air using SDR devices for signals representing live operations.
<br>

- **Data Challenges**: For each sample (signal) in the dataset, there are two levels of labels to support mutitask classification. The first level represents the modulation type, while the second level represents the signal class. There's a total of 12 distinct combinations of the two labels as shown with samples below: 

![Sample Signal Per Type!](code/sample_signal_per_type.png)

- **Anomaly Detection**: For the full scenario, you can refer to the this [notebook](code/Anomaly_Detection_MultiLabel.ipynb)

## License

**This project is licensed under the GNU General Public License v3.0. For more details, see the [LICENSE.md file](License.md).** 