/*
 * Title:        EdgeCloudSim - BaselineMobileDeviceManager
 *
 * Description:
 * Thin subclass of FlopMobileDeviceManager, identical in spirit to
 * DRLMobileDeviceManager but notifying BaselineEdgeOrchestrator instead.
 * Releases VRAM on cloudlet completion and records latency for that
 * time-slot's CVaR calculation.
 *
 * Licence:      GPL - http://www.gnu.org/copyleft/gpl.html
 */

package edu.boun.edgecloudsim.baseline;

import java.util.List;

import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEvent;

import edu.boun.edgecloudsim.applications.tutorial3_ai_flop.FlopMobileDeviceManager;
import edu.boun.edgecloudsim.core.SimManager;
import edu.boun.edgecloudsim.core.SimSettings;
import edu.boun.edgecloudsim.edge_client.Task;
import edu.boun.edgecloudsim.edge_orchestrator.EdgeOrchestrator;
import edu.boun.edgecloudsim.edge_server.EdgeVM;
import edu.boun.edgecloudsim.gpu_dual.DualChannelEdgeVm;

public class BaselineMobileDeviceManager extends FlopMobileDeviceManager {

    public BaselineMobileDeviceManager() throws Exception {
        super();
    }

    @Override
    protected void processCloudletReturn(SimEvent ev) {
        Task task = (Task) ev.getData();
        double latencyMs = (CloudSim.clock() - task.getCreationTime()) * 1000.0;

        EdgeOrchestrator orchestrator = SimManager.getInstance().getEdgeOrchestrator();
        if (orchestrator instanceof BaselineEdgeOrchestrator) {
            boolean executedOnEdge = task.getAssociatedDatacenterId() != SimSettings.CLOUD_DATACENTER_ID;
            if (executedOnEdge) {
                releaseVram(task);
            }
            ((BaselineEdgeOrchestrator) orchestrator).onTaskCompleted(task, latencyMs);
        }

        super.processCloudletReturn(ev);
    }

    private void releaseVram(Task task) {
        List<EdgeVM> vms = SimManager.getInstance().getEdgeServerManager()
                .getVmList(task.getAssociatedHostId());
        for (EdgeVM vm : vms) {
            if (vm.getId() == task.getAssociatedVmId() && vm instanceof DualChannelEdgeVm) {
                ((DualChannelEdgeVm) vm).releaseVram(task.getVramRequired());
                return;
            }
        }
    }
}
