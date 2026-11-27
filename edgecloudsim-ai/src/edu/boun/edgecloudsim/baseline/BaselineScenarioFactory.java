/*
 * Title:        EdgeCloudSim - Baseline Scenario Factory
 *
 * Description:
 * ScenarioFactory for the non-learning baseline comparison. Reuses the
 * exact same environment components as DRLScenarioFactory (FlopLoadGenerator,
 * DualChannelEdgeServerManager, DualChannelCloudServerManager,
 * tutorial3.SampleNetworkModel) -- only the orchestrator and mobile device
 * manager differ, matching the "only the decision-maker changes" design
 * this baseline exists to test.
 *
 * Licence:      GPL - http://www.gnu.org/copyleft/gpl.html
 */

package edu.boun.edgecloudsim.baseline;

import edu.boun.edgecloudsim.applications.tutorial3.SampleNetworkModel;
import edu.boun.edgecloudsim.applications.tutorial3_ai_flop.FlopLoadGenerator;
import edu.boun.edgecloudsim.cloud_server.CloudServerManager;
import edu.boun.edgecloudsim.core.ScenarioFactory;
import edu.boun.edgecloudsim.drl.EdgeEnergyManager;
import edu.boun.edgecloudsim.edge_client.MobileDeviceManager;
import edu.boun.edgecloudsim.edge_client.mobile_processing_unit.DefaultMobileServerManager;
import edu.boun.edgecloudsim.edge_client.mobile_processing_unit.MobileServerManager;
import edu.boun.edgecloudsim.edge_orchestrator.EdgeOrchestrator;
import edu.boun.edgecloudsim.edge_server.EdgeServerManager;
import edu.boun.edgecloudsim.gpu_dual.DualChannelCloudServerManager;
import edu.boun.edgecloudsim.gpu_dual.DualChannelEdgeServerManager;
import edu.boun.edgecloudsim.mobility.MobilityModel;
import edu.boun.edgecloudsim.mobility.NomadicMobility;
import edu.boun.edgecloudsim.network.NetworkModel;
import edu.boun.edgecloudsim.task_generator.LoadGeneratorModel;

public class BaselineScenarioFactory implements ScenarioFactory {

    private final int numOfMobileDevice;
    private final double simulationTime;
    private final String orchestratorPolicy;
    private final String simScenario;
    private final String iterationLabel;
    private final int episode;
    private final EdgeEnergyManager[] energyManagerHolder;
    private final String stateFilePath;

    public BaselineScenarioFactory(int numOfMobileDevice, double simulationTime,
                                    String orchestratorPolicy, String simScenario,
                                    String iterationLabel, int episode,
                                    EdgeEnergyManager[] energyManagerHolder,
                                    String stateFilePath) {
        this.numOfMobileDevice  = numOfMobileDevice;
        this.simulationTime     = simulationTime;
        this.orchestratorPolicy = orchestratorPolicy;
        this.simScenario        = simScenario;
        this.iterationLabel     = iterationLabel;
        this.episode             = episode;
        this.energyManagerHolder = energyManagerHolder;
        this.stateFilePath       = stateFilePath;
    }

    @Override
    public LoadGeneratorModel getLoadGeneratorModel() {
        return new FlopLoadGenerator(numOfMobileDevice, simulationTime, simScenario);
    }

    @Override
    public EdgeOrchestrator getEdgeOrchestrator() {
        return new BaselineEdgeOrchestrator(orchestratorPolicy, simScenario, iterationLabel,
                episode, energyManagerHolder, stateFilePath);
    }

    @Override
    public MobilityModel getMobilityModel() {
        return new NomadicMobility(numOfMobileDevice, simulationTime);
    }

    @Override
    public NetworkModel getNetworkModel() {
        return new SampleNetworkModel(numOfMobileDevice, simScenario);
    }

    @Override
    public EdgeServerManager getEdgeServerManager() {
        return new DualChannelEdgeServerManager();
    }

    @Override
    public CloudServerManager getCloudServerManager() {
        return new DualChannelCloudServerManager();
    }

    @Override
    public MobileDeviceManager getMobileDeviceManager() throws Exception {
        return new BaselineMobileDeviceManager();
    }

    @Override
    public MobileServerManager getMobileServerManager() {
        return new DefaultMobileServerManager();
    }
}
